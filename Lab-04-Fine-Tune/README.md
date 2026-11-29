# Lab 04 – Fine-Tuning a Generative Model using LoRA

## 1. Laboratory Session

**Laboratory:** Fine-Tuning a Generative Model using LoRA  
**Module:** PUSL3205 – Large Language Models and Generative AI  
**Tools and Technologies:** Python, PyTorch, Hugging Face Transformers, Datasets, PEFT, TRL and Jupyter Notebook  
**Pretrained Model:** SmolLM2-360M-Instruct  
**Fine-Tuning Method:** Low-Rank Adaptation (LoRA)

## 2. Objective

The objective of this practical was to fine-tune a pretrained language model using Low-Rank Adaptation (LoRA). The aim was to adapt the model to answer questions about a fictional plant-care shop called GreenLeaf Plant Care.

This practical also helped me understand how to prepare a custom dataset, configure LoRA, train a language model and compare its responses before and after fine-tuning.

## 3. Tasks and Implementation

The practical was completed using Python and the Hugging Face libraries in a Jupyter Notebook.

The following tasks were carried out:

**1. Environment Setup**
- Installed the required Python libraries.
- Checked hardware availability and used the CPU for training.

**2. Creating a Custom Dataset**
- Created a dataset containing 36 question-and-answer pairs for GreenLeaf Plant Care.
- Included information about plant recommendations, product prices, shop details, delivery services and basic plant care.

**3. Loading the Pretrained Model**
- Loaded the `HuggingFaceTB/SmolLM2-360M-Instruct` model and its tokenizer using Hugging Face Transformers.

**4. Preparing the Dataset**
- Converted the question-and-answer pairs into the model's chat format using the tokenizer's chat template.

**5. Configuring LoRA**
- Applied LoRA to the attention projection layers.
- Used a rank of 8, alpha of 16 and dropout of 0.05.
- Approximately 0.45% of the model parameters were trainable.

**6. Fine-Tuning the Model**
- Used the `SFTTrainer` from the TRL library.
- Trained the model for 3 epochs with a learning rate of 0.0002.
- Used a per-device batch size of 2 and gradient accumulation of 4 steps.

**7. Saving the Adapter**
- Saved the fine-tuned LoRA adapter and tokenizer.
- Verified that the adapter and tokenizer files were saved successfully.

**8. Testing the Models**
- Prepared five questions related to GreenLeaf Plant Care.
- Tested the original pretrained model.
- Loaded the fine-tuned adapter and tested the model using the same questions.
- Compared both sets of responses to observe the differences after fine-tuning.

## 4. Results and Evidence

The fine-tuning process completed successfully over 3 epochs and 27 training steps.

The model achieved the following results:

| Metric | Result |
|---|---:|
| Training epochs | 3 |
| Training steps | 27 |
| Final training loss | 2.8122 |
| Trainable parameters | 0.4508% |

The LoRA configuration allowed the model to be adapted by updating only a small portion of its parameters.

The fine-tuned adapter was successfully saved in the `greenleaf_lora/final_adapter` folder.

### Screenshots

**Environment and Dataset**

| Evidence | Screenshot |
|---|---|
| Environment setup | ![Environment Setup](screenshots/01-environment-setup.png) |
| Custom dataset creation | ![Dataset 1](screenshots/02A-custom-dataset.png) |
| Custom dataset preparation | ![Dataset 2](screenshots/02B-custom-dataset.png) |
| Custom dataset details | ![Dataset 3](screenshots/02C-custom-dataset.png) |
| Dataset output | ![Dataset 4](screenshots/02D-custom-dataset.png) |

**Model Configuration and Training**

| Evidence | Screenshot |
|---|---|
| Pretrained model loading | ![Pretrained Model](screenshots/03-pretrained-model.png) |
| LoRA configuration | ![LoRA Configuration](screenshots/03-lora-configuration.png) |
| Fine-tuning configuration | ![Training Configuration](screenshots/04A-training-configuration.png) |
| Training implementation | ![Training Implementation](screenshots/04B-training-configuration.png) |
| Training results | ![Training Results](screenshots/05-training-results.png) |

**Saving and Testing**

| Evidence | Screenshot |
|---|---|
| Saving the adapter | ![Adapter Saving](screenshots/06A-adapter-saving.png) |
| Saved adapter files | ![Adapter Files](screenshots/06B-saved-adapter-files.png) |
| Original model testing code | ![Testing Code](screenshots/07-original-model-testing-code.png) |
| Original model answers | ![Original Model](screenshots/08A-original-model-answers.png) |
| Fine-tuned model answers | ![Fine-Tuned Model](screenshots/09-fine-tuned-model-answers.png) |

## 5. Observations

After comparing the responses, I noticed that the fine-tuned model did not consistently perform better than the original model.

The original model provided general answers, while the fine-tuned model showed some changes in its responses. However, it still produced incorrect information, including an incorrect succulent price and an incomplete answer about delivery charges.

Both models also produced some incomplete responses because the maximum generation length was limited to 100 new tokens.

One possible reason for these limitations is the small dataset containing only 36 question-and-answer pairs. This practical demonstrated that fine-tuning does not always guarantee better responses, particularly when the training dataset is limited.

## 6. Learning Outcomes

Through this practical, I learned how to:

- Create a custom question-and-answer dataset.
- Load and prepare a pretrained language model.
- Understand and apply LoRA for parameter-efficient fine-tuning.
- Configure and use the SFTTrainer for model training.
- Save and verify a fine-tuned adapter.
- Compare the responses of original and fine-tuned language models.
- Identify limitations in model outputs and understand the importance of dataset quality and size.