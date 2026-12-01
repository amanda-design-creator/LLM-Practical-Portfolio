# Final Reflection – PUSL3205: Large Language Models and Generative AI

## 1. Introduction

Throughout the PUSL3205 module, I developed practical experience with machine learning, Large Language Models (LLMs), Transformer architectures, fine-tuning, Retrieval-Augmented Generation (RAG), and AI agents. The laboratory activities provided opportunities to apply theoretical concepts through implementation, experimentation, testing, and documentation.

At the beginning of the module, my understanding of these technologies was mainly theoretical. Progressing through the practical activities helped me understand how individual components work, how they can be combined, and what challenges arise when developing applications using them. Each practical introduced new concepts while building on knowledge gained from previous activities.

Overall, the practical portfolio helped me develop a clearer understanding of the process of building LLM-based applications, from preparing data and training models to integrating external information sources and developing agents capable of performing tasks.

## 2. Knowledge and Skills Gained

### Machine Learning and Text Classification

The first practical introduced me to text classification using traditional machine learning and neural network approaches. I gained experience with preparing text datasets, performing text preprocessing, converting text into numerical representations, training models, and evaluating their performance.

Working with Logistic Regression, Support Vector Machines (SVM), LSTM, and CNN models helped me understand that different approaches can be applied to the same classification problem. Comparing these approaches also highlighted the importance of data preparation, feature representation, model configuration, and evaluation when developing machine learning solutions.

An important lesson from this activity was that selecting a model alone does not guarantee good performance. The quality of the input data, preprocessing decisions, and evaluation process also influence the reliability of the results.

### LLMs and Prompt Engineering

The second practical explored how LLMs can be applied to everyday challenges. Through activities involving smart information capture, timetable generation, task identification, and adaptive replanning, I gained experience using language models to support practical tasks.

This activity helped me understand the importance of providing clear instructions and relevant context when interacting with an LLM. I also recognised that the usefulness of generated responses depends on how effectively the task is communicated to the model.

It demonstrated that LLMs can support different everyday activities, but their outputs still need to be reviewed to ensure that the generated information is relevant and appropriate.

### Transformer Models

Developing a small Transformer language model provided practical exposure to the process of building and training a language model. I gained experience with preparing a text dataset, tokenisation, embeddings, attention mechanisms, model configuration, training, and text generation.

This activity helped me connect theoretical concepts such as self-attention and autoregressive text generation with their implementation in a working model.

Monitoring the training process and examining the loss curve also helped me understand the importance of evaluating model behaviour rather than assuming that a successfully completed training process automatically produces good language generation.

The practical further highlighted the influence of model configuration and available computing resources. Working with a relatively small model made it easier to explore the underlying architecture while recognising the limitations of training language models with restricted resources.

### Fine-tuning with LoRA

The fine-tuning practical introduced me to adapting a pretrained language model using Low-Rank Adaptation (LoRA). I gained experience preparing a custom dataset, configuring the fine-tuning process, saving the trained adapter, and comparing responses from the original and fine-tuned models.

This activity helped me understand the difference between using a pretrained model directly and adapting it to a more specific task. I also learned how parameter-efficient fine-tuning can reduce the resources required compared with updating all the parameters of a model.

Comparing the original and fine-tuned model responses provided a practical way to examine the effects of adaptation. It also highlighted the importance of dataset quality, training configuration, and testing when determining whether fine-tuning has improved a model's suitability for a particular task.

### Retrieval-Augmented Generation

Building the RAG application helped me understand how external documents can be used to provide additional context to an LLM. I gained practical experience with document ingestion, text processing, embedding generation, vector storage, information retrieval, and generating responses using retrieved content.

One of the main lessons from this activity was that the quality of a RAG response depends not only on the language model but also on the information retrieved and supplied as context. Retrieving irrelevant or incomplete information can affect the quality of the generated response.

I also developed a better understanding of the importance of source tracking and checking whether generated answers are supported by retrieved information. This demonstrated how RAG can improve access to domain-specific knowledge while also showing that retrieval does not completely eliminate the possibility of incorrect or unsupported responses.

### AI Agents, Tools, and Memory

The final practical brought together several concepts explored throughout the module. I developed AI agents capable of using tools, maintaining persistent memory, accessing information through a RAG application, and interacting with external services.

Working with different tools helped me understand how an agent can interpret a request, determine which functionality is required, execute an appropriate tool, and use the result to produce a response.

The persistent memory implementation also demonstrated how information can be stored and retrieved across interactions, allowing an agent to retain useful context rather than treating every interaction independently.

A particularly valuable part of this practical was integrating an agent with Google Calendar through its API and OAuth authentication. I implemented functionality for checking schedules and creating calendar events. I then tested the event creation process and verified the created event in Google Calendar.

This experience helped me understand the additional considerations involved in connecting LLM applications to external services, including authentication, API configuration, date and time handling, and tool execution.

## 3. Challenges Encountered

One of the main challenges throughout the practical activities was configuring the development environment and ensuring that the required libraries, models, and dependencies worked together. Some implementations required troubleshooting when dependencies, configurations, or component interactions did not behave as expected.

Computing resources were another important consideration, particularly when working with Transformer models and fine-tuning. These activities helped me recognise that model size, training configuration, and available hardware can influence the feasibility and performance of an experiment.

As the practical activities became more advanced, integrating multiple components also became increasingly challenging. The RAG and AI agent activities required different components to work together, including document retrieval, language model responses, memory, and tool execution.

The Google Calendar integration introduced additional challenges involving cloud configuration, OAuth authentication, and communication with an external API. This demonstrated that developing an AI application involves more than implementing the language model itself. External dependencies and supporting services must also be configured and tested correctly.

I addressed these challenges by examining error messages, reviewing configurations, testing individual components, and making corrections before running the complete application again. This process helped me become more systematic in debugging and reinforced the importance of testing components individually before integrating them into a larger system.

## 4. Practical Achievements

Through the six laboratory activities, I gained experience developing and documenting different types of machine learning and LLM-based applications. These included text classification models, a small Transformer language model, a fine-tuned language model, a RAG application, and AI agents with tools and memory.

One particularly valuable achievement was developing an agent that could interact with Google Calendar. Testing its ability to retrieve schedules for different dates and create calendar events demonstrated how an LLM can be connected to external services to perform practical tasks.

Another important achievement was extending the RAG concepts explored in the earlier practical into the AI agent activity. This helped me understand how retrieval-based information access can be combined with other capabilities, such as persistent memory and tool execution, within a single application.

Maintaining the GitHub portfolio throughout the practical activities also improved my ability to organise source code, notebooks, screenshots, implementation details, and experimental results. Documenting the activities provided an opportunity to review the work completed and explain the purpose of the different components.

## 5. Overall Reflection

Overall, the practical activities helped me progress from understanding individual machine learning and LLM concepts to applying them in more complete implementations. I developed a clearer understanding of the differences between training a model, fine-tuning a pretrained model, retrieving external information to support a response, and using an agent to perform tasks through tools.

An important realisation was that developing a useful LLM-based application involves considerably more than selecting a language model. Data preparation, model configuration, prompt design, retrieval quality, memory management, tool selection, evaluation, and error handling all contribute to the behaviour of the final application.

The practical activities also demonstrated that different approaches address different requirements. Fine-tuning can adapt a pretrained model to a particular task, whereas RAG provides access to external information without requiring that information to be incorporated into the model's parameters through additional training. AI agents extend these capabilities by allowing models to interact with tools and external services.

However, I also recognised that these approaches introduce their own limitations. Fine-tuning depends on suitable training data and computing resources, RAG depends on retrieving relevant information, and agents can encounter problems when interpreting instructions or selecting and executing tools. These limitations reinforced the importance of evaluating applications rather than judging their quality solely by whether they run successfully.

The later practical activities were particularly valuable because they required integrating multiple technologies into working applications. They helped me appreciate both the potential of LLM-based systems and the engineering considerations involved in making them functional and reliable.

## 6. Areas for Further Improvement

There are several areas I would like to explore further following these practical activities.

One area is the evaluation of LLM-generated responses. Although I gained experience examining model outputs and testing application functionality, I would like to explore more systematic evaluation methods, including automatic evaluation metrics and human assessment. This would help me better understand response quality, factual accuracy, and consistency.

I would also like to experiment with additional RAG techniques to investigate how document chunking, embedding models, retrieval strategies, and reranking influence the relevance of retrieved information. Improving retrieval quality could help produce more accurate and better-supported responses.

Another area for improvement is AI agent reliability. I would like to explore more comprehensive testing approaches for tool selection, error handling, memory management, and interactions with external APIs. Testing a wider range of inputs and edge cases would help identify situations in which an agent may produce an incorrect response or fail to complete a task.

Finally, I would like to gain more experience with model optimisation and deployment. Exploring efficient inference techniques and different deployment approaches would help me understand how LLM applications can be made more practical when operating under resource and performance constraints.

## 7. Conclusion

The PUSL3205 practical activities provided valuable experience with machine learning, LLMs, Transformer architectures, fine-tuning, RAG, and AI agents. Through implementation, experimentation, and troubleshooting, I strengthened my technical skills and developed a better understanding of how these technologies can be applied and integrated.

The portfolio represents my progression throughout the module, from developing individual machine learning models to building applications that combine language models with external information sources, persistent memory, and tools.

Most importantly, the practical activities helped me recognise that successful LLM application development requires not only an understanding of model architectures but also careful consideration of data, evaluation, reliability, computing resources, and integration. This experience has provided me with a stronger foundation for further exploring and developing applications using Large Language Models and Generative AI.