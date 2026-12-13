| approach | trainable_params | train_acc | val_acc | test_acc | test_macro_f1 | time_s | time_definition |
|---|---|---|---|---|---|---|---|
| Full fine-tuning | 1,555,781 of 1,555,781 | 0.9969 | 0.894 | 0.8414 | 0.8391 | 272.7 | whole training loop incl. per-epoch validation |
| Classifier-head training | 628,773 of 1,555,781 | 0.9905 | 0.8995 | 0.8727 | 0.8716 | 255.9 | whole training loop incl. per-epoch validation |
| Features + LogisticRegression (multinomial, L2) [primary] | 0 (CNN frozen; sklearn classifier on 576-d features) | 0.9881 | 0.8764 | 0.8569 | 0.8551 | 46.0 | feature extraction (train+val+test) + fit of selected classifier |
| Features + LinearSVC | 0 (CNN frozen; sklearn classifier on 576-d features) | 0.9935 | 0.8764 | 0.8408 | 0.8377 | 55.7 | feature extraction (train+val+test) + fit of selected classifier |
| Features + RandomForest (300 trees) | 0 (CNN frozen; sklearn classifier on 576-d features) | 1.0 | 0.8641 | 0.8256 | 0.8206 | 67.4 | feature extraction (train+val+test) + fit of selected classifier |
