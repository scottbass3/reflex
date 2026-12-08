mod common;

use common::nearest;
use reflex_core::{Dataset, Example, Model, TrainConfig, Trainer};

fn data(n: usize, seed: u64) -> Dataset {
    Dataset::new(
        nearest::dataset(n, seed)
            .into_iter()
            .map(|(x, y)| Example::new(x, y))
            .collect(),
    )
}

fn small() -> TrainConfig {
    TrainConfig {
        d: 32,
        layers: 2,
        ff: 64,
        max_steps: 300,
        batch: 128,
        threads: 4,
        ..TrainConfig::default()
    }
}

#[test]
fn learns_saves_and_reloads() {
    let train = data(4000, 1);
    let test = data(500, 2);
    let model = Trainer::new(small()).fit(&train).unwrap();
    let ev = model.evaluate(&test, 0).unwrap();
    // three labels: chance is about 0.4 (the most frequent label)
    assert!(ev.accuracy > 0.55, "accuracy {}", ev.accuracy);

    let path = std::env::temp_dir().join("reflex-e2e.reflex");
    model.save(&path).unwrap();
    let loaded = Model::load(&path).unwrap();
    for (x, _) in nearest::dataset(20, 3) {
        assert_eq!(model.decide(&x).unwrap(), loaded.decide(&x).unwrap());
    }
    let (info, schema) = reflex_core::read_info(&path).unwrap();
    assert_eq!(info.labels, vec!["ahead", "left", "right"]);
    assert_eq!(schema.anchors, vec!["agent".to_string()]);
    std::fs::remove_file(path).ok();
}

#[test]
fn same_seed_same_model() {
    let train = data(600, 4);
    let cfg = TrainConfig {
        max_steps: 100,
        dropout: 0.1,
        noise: 0.1,
        pair_relations: true,
        ..small()
    };
    let a = Trainer::new(cfg.clone()).fit(&train).unwrap();
    let b = Trainer::new(cfg).fit(&train).unwrap();
    for (x, _) in nearest::dataset(10, 5) {
        assert_eq!(a.decide(&x).unwrap(), b.decide(&x).unwrap());
    }
}

#[test]
fn rejects_bad_data() {
    let one_label = Dataset::new(vec![Example::new(serde_json::json!({"a": 1}), "x"); 5]);
    assert!(Trainer::new(small()).fit(&one_label).is_err());
}
