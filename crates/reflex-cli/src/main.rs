//! `reflex`: train, decide, evaluate and inspect decision models on raw JSON.

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use reflex_core::{Dataset, Model, TrainConfig, Trainer};
use serde_json::Value;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "reflex", version, about = "Learns fast decisions from raw JSON")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Train a model on JSON Lines examples: {"input": {...}, "label": "...", "group"?: "..."}
    Train(Box<TrainArgs>),
    /// Decide for each JSON input read line by line (stdin by default)
    Decide {
        model: PathBuf,
        /// file of inputs, one JSON value per line
        #[arg(long)]
        input: Option<PathBuf>,
        /// also print the time spent per decision, in microseconds
        #[arg(long)]
        timing: bool,
    },
    /// Accuracy, macro-F1, calibration and confusion matrix on labeled examples
    Eval {
        model: PathBuf,
        #[arg(long)]
        data: PathBuf,
        /// 0 = all cores
        #[arg(long, default_value_t = 0)]
        threads: usize,
        #[arg(long)]
        json: bool,
    },
    /// Show what a model learned from: labels, entities, fields, training report
    Inspect {
        model: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args)]
struct TrainArgs {
    /// training examples (JSON Lines)
    #[arg(long)]
    data: PathBuf,
    /// model file to write
    #[arg(long)]
    out: PathBuf,
    /// default, fast or small-data
    #[arg(long, default_value = "default")]
    preset: String,
    /// share of the examples (or of the groups) kept for validation
    #[arg(long)]
    validation: Option<f32>,
    /// 0 = all cores
    #[arg(long)]
    threads: Option<usize>,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(long)]
    max_steps: Option<usize>,
    #[arg(long)]
    max_minutes: Option<f64>,
    /// relations between every pair of entities in the attention (slower)
    #[arg(long)]
    pair_relations: bool,
    /// no fields relative to the entities that occur once per input
    #[arg(long)]
    no_anchors: bool,
    #[arg(long)]
    quiet: bool,
    // advanced
    #[arg(long, help_heading = "Advanced")]
    d: Option<usize>,
    #[arg(long, help_heading = "Advanced")]
    layers: Option<usize>,
    #[arg(long, help_heading = "Advanced")]
    heads: Option<usize>,
    #[arg(long, help_heading = "Advanced")]
    ff: Option<usize>,
    #[arg(long, help_heading = "Advanced")]
    sigma: Option<f32>,
    #[arg(long, help_heading = "Advanced")]
    dropout: Option<f32>,
    #[arg(long, help_heading = "Advanced")]
    noise: Option<f32>,
    #[arg(long, help_heading = "Advanced")]
    label_smoothing: Option<f32>,
    #[arg(long, help_heading = "Advanced")]
    learning_rate: Option<f64>,
    #[arg(long, help_heading = "Advanced")]
    weight_decay: Option<f64>,
    #[arg(long, help_heading = "Advanced")]
    batch: Option<usize>,
    #[arg(long, help_heading = "Advanced")]
    patience: Option<usize>,
}

impl TrainArgs {
    fn config(&self) -> Result<TrainConfig> {
        let Some(mut c) = TrainConfig::preset(&self.preset) else {
            bail!(
                "unknown preset {:?}, expected one of {:?}",
                self.preset,
                TrainConfig::PRESETS
            );
        };
        macro_rules! set {
            ($($f:ident),*) => { $( if let Some(v) = self.$f { c.$f = v; } )* };
        }
        set!(
            validation,
            threads,
            seed,
            max_steps,
            d,
            layers,
            heads,
            ff,
            sigma,
            dropout,
            noise,
            label_smoothing
        );
        set!(learning_rate, weight_decay, batch, patience);
        if self.max_minutes.is_some() {
            c.max_minutes = self.max_minutes;
        }
        c.pair_relations |= self.pair_relations;
        c.anchors &= !self.no_anchors;
        Ok(c)
    }
}

fn train(a: &TrainArgs) -> Result<()> {
    let cfg = a.config()?;
    let data = Dataset::from_jsonl(&a.data)?;
    let labels = data.labels();
    if !a.quiet {
        eprintln!(
            "{} examples, {} labels: {}",
            data.len(),
            labels.len(),
            labels.join(", ")
        );
    }
    let quiet = a.quiet;
    let model = Trainer::new(cfg)
        .on_progress(|p| {
            if !quiet {
                eprintln!(
                    "step {:>6}/{}  loss {:.4}  val accuracy {:.4}  best {:.4}  {:.0} s",
                    p.step, p.max_steps, p.loss, p.val_accuracy, p.best_val_accuracy, p.seconds
                );
            }
        })
        .fit(&data)?;
    model
        .save(&a.out)
        .with_context(|| format!("writing {}", a.out.display()))?;
    let r = model.info().report.clone().expect("trained model");
    let size = std::fs::metadata(&a.out).map(|m| m.len()).unwrap_or(0);
    eprintln!(
        "{}: validation accuracy {:.4} (step {} of {}), {} parameters, {:.0} kB, {:.0} s",
        a.out.display(),
        r.val_accuracy,
        r.best_step,
        r.steps,
        r.params,
        size as f64 / 1000.0,
        r.seconds
    );
    Ok(())
}

fn decide(model: &PathBuf, input: &Option<PathBuf>, timing: bool) -> Result<()> {
    let m = Model::load(model)?;
    let reader: Box<dyn BufRead> = match input {
        Some(p) => Box::new(std::io::BufReader::new(
            std::fs::File::open(p).with_context(|| p.display().to_string())?,
        )),
        None => Box::new(std::io::stdin().lock()),
    };
    let mut out = std::io::stdout().lock();
    for (i, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line).with_context(|| format!("line {}", i + 1))?;
        let t0 = Instant::now();
        let d = m.decide(&v)?;
        let micros = t0.elapsed().as_micros() as u64;
        let mut j = serde_json::to_value(&d)?;
        if timing {
            j["micros"] = micros.into();
        }
        writeln!(out, "{j}")?;
        out.flush()?;
    }
    Ok(())
}

fn eval(model: &PathBuf, data: &PathBuf, threads: usize, json: bool) -> Result<()> {
    let m = Model::load(model)?;
    let ev = m.evaluate(&Dataset::from_jsonl(data)?, threads)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&ev)?);
        return Ok(());
    }
    println!("examples        {}", ev.examples);
    println!("accuracy        {:.4}", ev.accuracy);
    println!("macro-F1        {:.4}", ev.macro_f1);
    println!(
        "calibration     {:.4} (expected calibration error)",
        ev.calibration_error
    );
    if ev.unknown_labels > 0 {
        println!(
            "skipped         {} examples with a label the model does not know",
            ev.unknown_labels
        );
    }
    let w = ev.labels.iter().map(|l| l.len()).max().unwrap_or(4).max(6);
    println!("\nconfusion (rows: true, columns: predicted)");
    print!("{:w$}", "");
    for l in &ev.labels {
        print!("  {l:>w$}");
    }
    println!();
    for (l, row) in ev.labels.iter().zip(&ev.confusion) {
        print!("{l:w$}");
        for n in row {
            print!("  {n:>w$}");
        }
        println!();
    }
    Ok(())
}

fn inspect(model: &PathBuf, json: bool) -> Result<()> {
    let (info, schema) = reflex_core::read_info(model)?;
    if json {
        let v = serde_json::json!({"info": info, "schema": {
            "slots": schema.slots, "anchors": schema.anchors,
            "numeric_fields": schema.num_fields, "categorical_fields": schema.cat_fields,
            "comparable_numeric": schema.pair_num, "comparable_strings": schema.pair_cat,
        }});
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    println!(
        "{} ({}, written by reflex {})",
        model.display(),
        info.format,
        info.reflex_version
    );
    println!("labels          {}", info.labels.join(", "));
    println!("entities        {}", schema.slots.join(", "));
    println!(
        "anchors         {}",
        if schema.anchors.is_empty() {
            "none".into()
        } else {
            schema.anchors.join(", ")
        }
    );
    let own: Vec<&String> = schema.num_fields.iter().filter(|f| !f.contains('~')).collect();
    println!(
        "numeric fields  {} ({} more relative to the anchors)",
        own.len(),
        schema.num_fields.len() - own.len()
    );
    println!("string fields   {}", schema.cat_fields.len());
    if info.net.pair_rel {
        let mut c = schema.pair_num.clone();
        c.extend(schema.pair_cat.iter().cloned());
        println!("pair relations  on: {}", c.join(", "));
    } else {
        println!("pair relations  off");
    }
    let n = &info.net;
    println!(
        "network         d {}, {} layers, {} heads, ff {}",
        n.d, n.layers, n.heads, n.ff
    );
    println!("temperature     {:.2}", info.temperature);
    if let Some(r) = &info.report {
        println!(
            "training        {} examples ({} train, {} validation), {} steps, best at {}, {:.0} s, seed {}",
            r.examples, r.train, r.validation, r.steps, r.best_step, r.seconds, r.seed
        );
        println!(
            "validation      accuracy {:.4}, macro-F1 {:.4}",
            r.val_accuracy, r.val_macro_f1
        );
        println!("parameters      {}", r.params);
    }
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Train(a) => train(&a),
        Cmd::Decide { model, input, timing } => decide(&model, &input, timing),
        Cmd::Eval {
            model,
            data,
            threads,
            json,
        } => eval(&model, &data, threads, json),
        Cmd::Inspect { model, json } => inspect(&model, json),
    }
}
