The expectations are written once, before implementation of any model relevant details.

I will simply try to guess accuracy on split test and validation

# LLM

for the llm, eg no trainig, no fine tuning i expect 75-80% percentage in accuracy no matter the split eg overall.

i will try to measure the difference between tensor storage types and quantization and expect nothing much below or over this threashold

# Pretrained Transformer

a pretrained transformer, evaluated with argmax directly on the logits resulting from the layers + attention i expect 60-63% on test and a little over 75% on validation since the model will probably learn short cuts again because of the world overlapping as seen in the first project

# Randomly Initialized Transformer

i believe this will be basically 50/50 on test and close to 70 on valid so pretty close to the LSTM, i don't think the transformer will do better than the lstm at this scale.

This file will not be changed after work on models and validation runs have started