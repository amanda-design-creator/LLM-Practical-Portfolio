# Lab 03 – Developing a Tiny Transformer Language Model

## 1. Laboratory Session

- **Laboratory:** Developing a Tiny Transformer Language Model
- **Module:** PUSL3205 – Large Language Models and Generative AI
- **Tools and Technologies:** Python, PyTorch, Jupyter Notebook and Gradio
- **Dataset:** TinyStories (Hugging Face)

## 2. Objective

The objective of this practical was to understand how Transformer language models work by building and training a small character-level model using the TinyStories dataset.

The main goal was to train the model to predict the next character in a sequence and generate new stories from user-provided prompts.

## 3. Tasks and Implementation

The practical was completed using Python and PyTorch in a Jupyter Notebook.

The following tasks were carried out:

- **Dataset Loading:** Used the TinyStories dataset from Hugging Face (`roneneldan/TinyStories`). A total of 10,000 stories were selected, with 9,000 used for training and 1,000 for validation.
- **Data Preprocessing:** Created a character vocabulary and converted text characters into numerical IDs for model training.
- **Transformer Model:** Built a character-level Transformer using token embeddings, positional embeddings, self-attention and feed-forward layers.
- **Model Training:** Trained the model for 15 epochs and monitored training and validation loss.
- **Training Visualisation:** Plotted training and validation loss to observe the model's learning progress.
- **Model Evaluation:** Evaluated the model using validation loss and perplexity.
- **Story Generation:** Generated text using different prompts and temperature settings.
- **Model Saving:** Saved the trained model, configuration and character vocabulary for future use.
- **Gradio Interface:** Created a simple interface using Gradio to allow users to enter prompts and generate stories.

## 4. Results and Evidence

The following screenshots demonstrate the main stages and results of the practical.

### Dataset and Preprocessing

**Dataset preview and sample stories**

![Dataset Preview](results/01-dataset-preview.png)

**Distribution of story lengths**

![Dataset Length Distribution](results/02-dataset-length-distribution.png)

### Model Training

**Training process and epoch results**

![Model Training](results/03-model-training.png)

**Training and validation loss**

![Training Loss Curve](results/04-training-loss-curve.png)

### Model Evaluation

After 15 epochs of training, the model achieved the following results:

| Evaluation Metric | Result |
|---|---:|
| Final training loss | 1.5118 |
| Final epoch validation loss | 1.4001 |
| Validation loss (separate evaluation) | 1.4075 |
| Validation perplexity | 4.09 |

![Model Evaluation](results/05-model-evaluation.png)

The separately calculated validation loss differs slightly from the final epoch validation loss because it was evaluated using 20 randomly sampled validation batches.

### Transformer Configuration Experiment

Different numbers of Transformer layers and attention heads were tested to compare their validation loss.

| Configuration | Validation Loss |
|---|---:|
| 1 layer, 2 heads | 2.8802 |
| 2 layers, 2 heads | 2.8675 |
| 2 layers, 4 heads | 2.8823 |

![Transformer Configuration Comparison](results/06-transformer-configuration-comparison.png)

### Story Generation and Gradio Interface

The trained model generated stories from user-provided prompts. A Gradio interface was also created to make testing the model easier.

![Gradio Chat Interface](results/07-gradio-chat-interface.png)

## 5. Observations

- Training and validation loss generally decreased during the 15 epochs, indicating that the model was learning patterns from the dataset.
- The model achieved a separate evaluation validation loss of 1.4075 and a perplexity of 4.09.
- Changing the number of Transformer layers and attention heads affected validation loss, although the differences between the tested configurations were small.
- The model generated text based on the provided prompts, but the stories were not always grammatically correct or meaningful.
- Lowering the temperature changed the generated text but did not completely solve issues with repetition and unclear sentences.
- The Gradio interface provided a convenient way to interact with the trained model.

## 6. Learning Outcomes

Through this practical, I gained a better understanding of how Transformer language models work and how they can be implemented using PyTorch.

I learned how to prepare text data for a character-level language model, build a Transformer architecture, train and evaluate the model, and interpret results using validation loss and perplexity.

I also gained experience in visualising training results, experimenting with model configurations, saving a trained model and creating a simple text-generation interface using Gradio.

Overall, this practical helped me understand the process of building a small language model and the limitations of smaller models when generating meaningful text.