# Lab 03 – Developing a Tiny Transformer Language Model

## 1. Laboratory Session

**Lab:** 03 – Developing a Tiny Transformer Language Model  
**Topic:** Building and training a small Transformer model using PyTorch.

## 2. Objective

The aim of this lab was to understand how a Transformer language model works by building and training a small model using the TinyStories dataset.

The main goal was to train the model to predict the next character in a sequence and use it to generate new stories from a given prompt.

## 3. Tasks and Implementation

The practical was completed using Python and PyTorch in a Jupyter Notebook.

The following tasks were carried out:

- **Dataset Loading:** Used the TinyStories dataset from Hugging Face (`roneneldan/TinyStories`). A total of 10,000 stories were selected and divided into 9,000 training stories and 1,000 validation stories.

- **Data Preprocessing:** Prepared the text data for training by creating a character vocabulary and converting characters into numerical IDs that the model could understand.

- **Transformer Model:** Built a small character-level Transformer model with token embeddings, positional embeddings, self-attention and feed-forward layers.

- **Model Training:** Trained the model using 15 epochs and monitored the training and validation loss after each epoch.

- **Training Visualisation:** Plotted the training and validation loss to observe how the model improved during training.

- **Model Evaluation:** Evaluated the model using validation loss and perplexity to check how well it predicted the next character.

- **Story Generation:** Used different prompts and temperature settings to generate new text using the trained model.

- **Model Saving:** Saved the trained model, its configuration and character vocabulary so that it could be used again without training from the beginning.

- **Gradio Interface:** Created a simple chat interface using Gradio where a user can enter a prompt and receive a generated story.

## 4. Results and Evidence

The following screenshots show the main tasks and results from the practical.

### Dataset and Preprocessing

**Dataset preview and sample stories**

![Dataset Preview](results/01-dataset-preview.png)

**Distribution of story lengths**

![Dataset Length Distribution](results/02-dataset-length-distribution.png)

### Model Training

**Training process and epoch results**

![Model Training](results/03-model-training.png)

**Training and validation loss graph**

![Training Loss Curve](results/04-training-loss-curve.png)

### Model Evaluation

After training for 15 epochs, the model achieved the following results:

| Evaluation Metric | Result |
|---|---:|
| Final training loss | 1.5118 |
| Final epoch validation loss | 1.4001 |
| Validation loss (evaluation) | 1.4075 |
| Validation perplexity | 4.09 |

![Model Evaluation](results/05-model-evaluation.png)

The evaluation loss is slightly different from the final epoch validation loss because it was calculated separately using 20 randomly sampled validation batches.

### Transformer Configuration Experiment

Different numbers of Transformer layers and attention heads were tested to compare their validation loss.

| Configuration | Validation Loss |
|---|---:|
| 1 layer, 2 heads | 2.8802 |
| 2 layers, 2 heads | 2.8675 |
| 2 layers, 4 heads | 2.8823 |

![Transformer Configuration Comparison](results/06-transformer-configuration-comparison.png)

### Story Generation and Gradio Interface

The trained model was used to generate stories from user-provided prompts. A simple Gradio interface was also created to make it easier to interact with the model.

![Gradio Chat Interface](results/07-gradio-chat-interface.png)

## 5. Observations

- The training and validation loss generally decreased during the 15 epochs, showing that the model was learning patterns from the dataset.
- The final evaluation produced a validation loss of 1.4075 and a perplexity of 4.09.
- Changing the number of Transformer layers and attention heads affected the validation loss, although the differences between the tested configurations were small.
- The model was able to generate text based on the prompts provided. However, the generated stories were not always grammatically correct or meaningful.
- Lowering the temperature changed the generated text, but it did not completely solve the problem of unclear or repeated sentences.
- The Gradio interface provided a simple way to test the model without directly running the generation function in a notebook cell.

## 6. Learning Outcomes

Through this practical, I gained a better understanding of how Transformer language models work and how they can be built using PyTorch.

I learned how to prepare text data for a character-level language model, build a Transformer architecture, train it using a dataset and evaluate its performance using validation loss and perplexity.

I also learned how to visualise training results, experiment with different model settings, save a trained model and use Gradio to create a simple interface for text generation.

Overall, this practical helped me understand the basic process of building and training a language model, as well as some of the limitations of smaller models when generating meaningful text.
