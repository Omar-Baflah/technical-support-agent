# Package and Version Compatibility

The support-agent requires transformers version 4.40 or newer to support the AutoModelForSequenceClassification and AutoModelForQuestionAnswering classes used by Model A and Model B. The peft library must be version 0.10 or newer to use LoraConfig with the target_modules list required for Model C. The trl library's SFTTrainer changed its constructor arguments in version 0.9, so the training script targets trl>=0.9. Package versions are pinned in requirements.txt, and upgrading torch independently of transformers can break tokenizer serialization.
