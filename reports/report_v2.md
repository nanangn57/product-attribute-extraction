# From Sequence Tagging to Fine-Tuned and Compiled Language Models: A Review and Evaluation of Product Attribute Value Extraction

## 1. Motivation and problem

Structured product attributes such as brand, colour, size, material or capacity are what make an e-commerce catalogue usable. It powers faceted filters (for example, filtering by brand and colour), it improves search matching and ranking, and it feeds product recommendation, comparison tables and catalogue-quality checks. In a marketplace, thousands of new products are uploaded every day by many different sellers, usually as free-text titles and descriptions with missing or inconsistent attributes. The attribute values therefore have to be extracted automatically from this text, a task known as product attribute value extraction (AVE), and the extraction must be both effective, meaning that the extracted values are correct, and efficient, meaning that it is fast enough to keep up with the upload stream.

The difficulty lies in the trade-off between these two goals, because catalogues are very large. Traditional methods are cheap to run but have clear limits. Rules and dictionaries have low recall and need manual work for every category [2][3]. Supervised taggers need labelled data for each attribute [1][5]. Both work only with a fixed set of attributes and values [4][12] and cannot produce normalised or implicit values [15][20]. Large language models (LLMs) are more flexible and more accurate; GPT-4, for example, reaches about 85% F1 without task-specific training [1]. However, LLMs generate their output token by token, which makes them slow and costly at catalogue scale.

This report reviews the development of AVE methods, from sequence tagging to fine-tuned and compiled language models, and evaluates which of them offers the best balance between accuracy and efficiency.

## 2. Review of current methodologies

### 2.1. Problem formulation

In the literature, AVE takes a product text and a set of target attributes and returns the value of each attribute, or "n/a" when the text does not mention it. When the attribute names must also be predicted, the task is sometimes called Product Attribute Value Identification (PAVI) [15]. Its outputs support faceted search, ranking, recommendation, product comparison and product knowledge graphs. Over the years, researchers have framed the problem in four main ways, summarised in Table 1.

Table 1. Main problem formulations for attribute value extraction.

| Formulation | Input and output | Strength | Weakness |
|---|---|---|---|
| Sequence tagging (NER-style, BIO tags) [4] | Input tokens; one tag per token for each attribute | Fast, output grounded in the text, cheap encoders | Closed attribute set; cannot produce values that are not substrings of the input |
| Attribute as query, or question answering [5][6] | Text and an attribute name; the value span | One model scales to thousands of attributes | One forward pass per attribute, so cost grows with the number of attributes |
| Classification [8] | Text; a value from a fixed vocabulary | Handles implicit values | Requires closed value vocabularies |
| Generative (sequence-to-sequence or LLM) [14][15][1] | Text and optionally a schema; all attribute-value pairs, e.g. as JSON | Open-world, supports normalisation and implicit values, one pass for all attributes | Token-by-token decoding is slow and expensive; risk of hallucination |

### 2.2. Evolution of the solutions

#### 2.2.1. Rules, dictionaries and classical machine learning (around 2006 to 2015)

Early systems matched each attribute with regular expressions, gazetteers and dictionaries, such as brand lists or unit patterns that detect a number followed by "GB", "mAh" or "ml". They also used seed-based bootstrapping and conditional random fields (CRFs) [2][3]. Their advantages are almost zero inference cost and fully explainable output. Their drawbacks are low recall, brittleness when sellers write values in unexpected ways, and heavy manual maintenance for every category. In summary, these methods are very cheap but do not scale to new categories, since every new attribute requires new rules.

#### 2.2.2. Neural sequence tagging and question answering (2018 to 2020)

| Year | Work | Idea |
|---|---|---|
| 2018 | OpenTag [4] | BiLSTM-CRF with attention and active learning; open with respect to unseen values |
| 2019 | SU-OpenTag and AE-110K [5] | The attribute is given as a query, so one model covers thousands of attributes; released the AE-110K dataset (AliExpress) |
| 2020 | AVEQA [6] | Attribute value extraction as multi-task question answering |
| 2020 | TXtract [7] | Taxonomy-aware extraction for thousands of product categories |
| 2020 | M-JAVE [8] | Multimodal (text and image) joint attribute prediction and value extraction |

Neural taggers learn extraction patterns from labelled data instead of hand-written rules, and the attribute-as-query idea [5] allows one model to cover thousands of attributes. However, these models remain extractive and can only return values that appear verbatim in the text.

#### 2.2.3. Pre-trained language models, open-world and generative extraction (2021 to 2023)

| Year | Work | Idea |
|---|---|---|
| 2021 | AdaTag [9] | Multi-attribute extraction with adaptive (hyper-network) decoding |
| 2021 | QUEACO [10] | Teacher-student training with weak labels from user behaviour data; adds value normalisation |
| 2022 | MAVE dataset [11] | 2.2 million Amazon products, 3 million annotations, 1,257 categories |
| 2022 | OA-Mine [12] | Open-world attribute mining with weak supervision |
| 2022 | Knowledge-driven query expansion [13] | Improves macro-F1 by 6.08 points on rare and ambiguous attributes |
| 2022 to 2023 | Generative AVE [14][15][16] | T5 and BART models generate attribute-value sequences without a task-specific architecture |

Pre-trained encoders such as BERT became the standard backbone, and large datasets such as MAVE appeared [11]. Generative sequence-to-sequence models [14][15] showed that a single model can output all attribute-value pairs at once, including values that are not literal substrings of the input. This line of work prepared the ground for LLMs.

#### 2.2.4. LLM prompting and fine-tuning (2023 to 2024)

| Year | Work | Key finding |
|---|---|---|
| 2023 to 2024 | ExtractGPT [1] | GPT-4 reaches an average F1 of 85% with attribute descriptions and demonstrations, 5 points above the best pre-trained language model baseline; Llama-3-70B performs nearly as well; fine-tuned GPT-3.5 matches GPT-4 but generalises worse to unseen values |
| 2024 | WDC-PAVE [17] | GPT-4 reaches an F1 of 91%, 10% above SU-OpenTag, AVEQA and MAVEQA; LLMs can also normalise values (units, name expansion) |
| 2024 | LLM-Ensemble [18] | Weighted ensemble of several LLMs deployed at Walmart, improving gross merchandise value and click-through rate |
| 2024 | LLMs for PAVI [19] | Two-step prompting, retrieved demonstrations and instruction fine-tuning of LLaMA and Mistral |
| 2024 | ImplicitAVE [20], EIVEN [21] | Multimodal LLMs for implicit values, i.e. values that never appear verbatim in the text |

LLMs outperform earlier approaches in accuracy and flexibility: they handle open attribute sets and normalisation and need little or no labelled data. However, their cost and latency per product are orders of magnitude higher than those of a BERT tagger.

#### 2.2.5. Making LLM extraction cheap and fast (2024 to 2026)

| Year | Work | Efficiency technique | Reported result |
|---|---|---|---|
| 2024 | EAVE [22] | Encode the product context once, cache it, and use a light encoder for each attribute | Large efficiency gains with little or no loss in accuracy |
| 2025 | Self-refinement for AVE [23] | Negative result | Self-correction adds cost without significant gains; fine-tuning is preferable at large volumes |
| 2026 | Hyper-Parallel Decoding [24] | Decode independent attribute values in parallel and place several products in one prompt | Up to 13.8 times lower cost and time, with no loss in quality |
| 2026 | Scaling AVE with Parallel Decoding [25] | Distil a foundation LLM into Qwen3-4B combined with parallel decoding | 85% accuracy, comparable to the teacher, with 92% lower inference cost |
| 2026 | Hybrid generative-tagging decoding [26] | A tagging head copies frequent values from the text; the generator handles only rare or normalised values | 10% higher coverage, 63% more correct pairs and 44% lower latency |
| 2026 | SynthAVE [27] | LLM-generated labels validated by majority vote across several LLMs | Synthetic training data at industrial scale |
| 2026 | Beyond Exact Match [28] | Evaluation study on MAVE | The evaluation protocol causes about 23 times more F1 variance than the choice of model; 23.2% label noise in MAVE |

Current research no longer asks whether LLMs can perform attribute value extraction, but how to make them cheap. The main techniques are smaller distilled models, parallel or hybrid decoding and synthetic training data, and small fine-tuned models can match much larger teachers at a fraction of the cost [25].

### 2.3. Techniques for making LLM extraction cheap and fast

These techniques can be viewed as parts of one pipeline whose goal is to let the expensive LLM process as few tokens as possible.

The most effective technique is to move the work from a large model to a small one through distillation. A strong LLM labels a few thousand products, and a small student model (a BERT tagger, T5, GLiNER or an LLM with 0.5 to 4 billion parameters) is fine-tuned on those labels. A distilled Qwen3-4B matches its teacher at 92% lower cost [25], and the same approach works for general information extraction and named entity recognition [29][30][31] as well as for attribute value extraction in QUEACO [10]. Parameter-efficient methods such as LoRA [32] and QLoRA [33] make this fine-tuning feasible on a single consumer GPU or on Apple Silicon. A related idea is to transfer an adapter trained on a large model (for example, 7 billion parameters) directly to a small model (for example, 0.6 billion parameters). Trans-LoRA [34], LoRA-X [35], Cross-LoRA [36] and TiTok [37] achieve this with little or no data, but the reported gains are modest; Cross-LoRA, for instance, reports at most a 5.26% relative improvement on commonsense question answering [36]. These methods have only been tested on reasoning and question-answering tasks and not on structured extraction, which leaves an open research gap. A related line of work removes the training step altogether: text-conditioned hypernetworks generate the adapter directly from a task description or a few examples in a single forward pass [46][47], and Program-as-Weights [43] uses this idea to compile a text specification into an adapter for a 0.6B model within seconds (Section 2.4.3).

A second group of techniques reduces how often the LLM is called. In a cascade, a cheap model handles most products and only low-confidence items are passed to the large LLM [38][39][40][41]. For attribute value extraction, the confidence signal can be the token log-probability, the tagger's softmax score, or the agreement between two cheap models. The LLM can also be kept out of the online path entirely and used only to build data, such as discovering schemas, generating synthetic training labels [27] and building normalisation dictionaries, while cheap models serve the traffic.

A third group makes each call cheaper without reducing accuracy. This includes extracting all attributes in a single call with a JSON schema, batching several products per prompt with a shared and cached prefix, and using high-throughput serving with constrained JSON decoding [42]. Parallel decoding of independent values [24] and hybrid tagging and generation [26] reduce latency further. Some popular techniques should be avoided: self-refinement loops add tokens without improving accuracy [23], and long few-shot prompts on every call multiply the cost, so it is better to retrieve one to three demonstrations or to fine-tune the model.

### 2.4. Background on the methods experimented

The experiment in Section 3 compares three ways of turning a pre-trained model into an attribute extractor: fine-tuning an encoder as a span tagger, fine-tuning a small LLM with a low-rank adapter, and compiling a text specification into an adapter without training. A small LLM that is only prompted serves as the control. This section explains the idea behind each approach; the concrete settings used in the experiment are given in Section 3.2.

#### 2.4.1. Attribute-as-query span tagging (SU-OpenTag with BERT)

Sequence tagging treats extraction as labelling every input token. In the BIO scheme [48], a token is tagged B if it begins a value, I if it continues one and O otherwise, so every value is a contiguous span of the input. OpenTag [4] applied this scheme to product titles with a BiLSTM-CRF, but, like earlier named entity recognition approaches, it needs a separate set of tags for each attribute, so the label set and the model grow with the number of attributes. SU-OpenTag [5] removes this limit by treating the attribute as a query. As shown in the figure below, the title and the attribute name are encoded separately with BERT and a BiLSTM, an attention layer relates the title tokens to the attribute, and a CRF layer outputs one global set of B, I and O tags that marks the value of the queried attribute only. A single model can therefore cover thousands of attributes (up to 8,906 in the original study), and what it learns about locating a value is shared across attributes, which helps attributes with few training examples. The price is one forward pass for every pair of product and attribute.

![SU-OpenTag architecture](figures/suopentag_architecture.png)

Source: Xu et al. [5], Figure 2.

BERT [44] is a natural backbone for this formulation. It is a Transformer encoder [49] pre-trained on large text corpora, and its input format "[CLS] text A [SEP] text B [SEP]" was designed for text pairs such as a question and a passage. A simpler variant of SU-OpenTag, which we use, therefore places the attribute name in the first segment and the product text in the second and lets self-attention model the interaction between them, so the same token can be tagged as part of a value for one attribute and as O for another. The figure below illustrates this with a title from OA-Mine: the query "brand" selects "ellie shoes", while the query "color" selects "red patent" from the same title. Fine-tuning adds only a linear classification layer and updates all weights of the encoder.

![Attribute-as-query BERT tagger](figures/bert_tagger.png)

Source: own illustration.

A prediction needs a single encoder pass without token-by-token generation, which makes taggers fast. Their main limitation is that they are extractive: they can only return substrings of the input, so normalised or implicit values need a separate step, and they need labelled examples for every attribute [26].

#### 2.4.2. Parameter-efficient fine-tuning of a small LLM (LoRA)

A generative LLM can output all attribute-value pairs of a product in one pass, for example as a JSON object, and can also produce normalised or implicit values (Section 2.2.4). Full fine-tuning of such a model updates all of its weights and stores a complete copy of the model for every task. Parameter-efficient fine-tuning (PEFT) instead keeps the pre-trained weights frozen and trains a small number of added parameters, for example small adapter layers inserted between the existing layers [50] or trainable vectors prepended to the keys and values of every attention layer, known as prefix-tuning [51].

LoRA [32] is the most widely used PEFT method. It builds on the observation that fine-tuning changes a pre-trained model only within a subspace of low dimension [52]. For a frozen weight matrix W with d rows and k columns, LoRA learns the update as the product of two small matrices, so the adapted weight is W + (α/r)·BA, where B has d rows and r columns, A has r rows and k columns, the rank r is much smaller than d and k, and α is a scaling factor. B is initialised to zero, so training starts exactly from the pre-trained model, and after training the product BA can be merged into W, so the adapter adds no inference latency. The figure below shows this structure for one weight matrix.

![LoRA](figures/lora.png)

Source: Hu et al. [32], Figure 1.

 With ranks between 8 and 64, typically 1% or less of the parameters are trained, which reduces memory enough to fine-tune on a single consumer GPU or a laptop, especially in combination with quantisation [33]. Since the base model is shared, one copy can serve many tasks by swapping adapters of a few tens of megabytes.

For attribute extraction, the model is trained with supervised fine-tuning on pairs of a prompt containing the product text and the attribute schema and a target containing the expected output. This is the usual way to implement the small-model fine-tuning and distillation described in Section 2.3. LoRA reduces the cost of training but not of inference: the fine-tuned model still generates its output token by token, so its latency is that of the base model, and every new task or schema requires labelled data and a new training run.

#### 2.4.3. Compiling a specification into weights (Program-as-Weights)

Prompting and fine-tuning are two extremes. A prompt describes the task in text and needs no training, but the model has to read the instructions and examples again for every input, and small models follow them poorly. Fine-tuning stores the task in the weights, but requires labelled data and a training run for every task. Hypernetworks [53], networks that generate the weights of another network, offer a middle way. Text-conditioned hypernetworks such as HyperTuning [46] and Text-to-LoRA [47] generate prefix or LoRA parameters from a few examples or a task description in a single forward pass, so a model can be adapted to a new task without gradient training.

Program-as-Weights (PAW) [43] frames this idea as programming. The user describes a "fuzzy function", a task that is easy to describe in words but hard to implement with rules, such as classifying log lines or repairing malformed JSON, in a natural-language specification, optionally with input and output examples. A neural compiler turns the specification into a program, and a small frozen interpreter model executes the program on each input, in the same way as a runtime executes compiled code (figure below).

![Program-as-Weights overview](figures/paw_overview.png)

Source: Zhang et al. [43], Figure 1.

The program has two parts. The discrete part is a pseudo-program: a cleaned-up restatement of the task with a few examples, written by an off-the-shelf Qwen3-4B model that is not trained, and placed before every input. The continuous part is a LoRA adapter for the interpreter. It is produced by a second Qwen3-4B model, the LoRA compiler, whose hidden states are mapped to mixing weights over a shared set of learned low-rank matrices, yielding a rank-64 adapter on all attention and feed-forward projections of the interpreter. The discrete part makes the interpreter robust to typos and ambiguity in the specification, while the continuous part provides behavioural control that text alone cannot give [43]. An earlier version of PAW generated a prefix-tuning key-value cache [51] instead of LoRA weights, which performed worse. Only the LoRA compiler is trained; the interpreter (Qwen3-0.6B [45]) stays frozen, so one copy of it can run any number of programs by swapping adapters. The figure below shows how the three components fit together.

![Program-as-Weights architecture](figures/paw_architecture.png)

Source: Zhang et al. [43], Figure 2.

The LoRA compiler is trained on FuzzyBench, a dataset of 10 million examples covering more than 800 categories of general fuzzy text tasks such as classification, parsing and format conversion. The dataset is entirely synthetic: both the task specifications and their input and output examples were generated by gpt-5.2, and the verified test set keeps only examples on which gpt-5.2 and gpt-5-mini agree [43]. On this benchmark, a Qwen3-0.6B interpreter running PAW programs is reported to outperform direct prompting of Qwen3-32B (73.8% against 68.7% exact match) while using about one fiftieth of the inference memory, and its quantised version runs at about 30 tokens per second on a MacBook M3 [43]. Compared with LoRA fine-tuning, PAW replaces a training run of minutes to hours by a single forward pass of the compiler and needs only a few examples; compared with prompting, it moves the task knowledge from the prompt into the weights. It is not clear, however, whether the result on FuzzyBench transfers to product attribute extraction, which involves real seller-written text, domain-specific attribute schemas and exact-match evaluation against human labels rather than against GPT outputs. PAW was therefore included to test whether a compiler trained on general synthetic tasks produces a competitive extractor for this specific real-world task with only a few examples and no task-specific training.

#### 2.4.4. Zero-shot and few-shot prompting

In-context learning [54] adapts a model to a task through the prompt alone, without changing any weights. In zero-shot prompting the prompt contains only the instructions, here the attribute schema and the output format; in few-shot prompting it also contains a few labelled demonstrations. For attribute extraction, ExtractGPT [1] showed that GPT-4 benefits clearly from attribute descriptions and demonstrations. The ability to learn from demonstrations, however, grows with model size [54], and every demonstration lengthens the prompt and therefore the processing time of every input. Prompting a small model with the same examples that are given to PAW and with the same prompt format that is used to train the LoRA model therefore serves as a control that shows how much fine-tuning or compiling adds.

## 3. Experimental design

### 3.1. Objective

The experiment measures the effectiveness (accuracy) and efficiency (speed) of representative methods on two e-commerce datasets, one with short product titles and one with longer inputs consisting of a title and a description. The goal is to identify which current approach offers the best trade-off for large-scale extraction on modest hardware.

### 3.2. Methods

#### 3.2.1. Selected methods and rationale

Table 2. Methods evaluated in the experiment.

| Method | Overview | Parameters | Reason for selection |
|---|---|---|---|
| BERT tagger, SU-OpenTag style [5][44] | An encoder tags the value span for each pair of product and attribute | 108.9 million, all fine-tuned | Strongest widely used pre-LLM approach and a cheap baseline |
| Qwen3-0.6B with LoRA [32][45] | A small LLM fine-tuned with a low-rank adapter to output JSON | 596.0 million frozen base and 10.1 million trained adapter | Representative of the approach of fine-tuning a small LLM described in Sections 2.3 and 2.4.2 |
| Program-as-Weights (PAW) [43] | A compiler model turns a text specification into a LoRA adapter for a 0.6B interpreter model | 596.0 million frozen base and 40.4 million generated adapter per program; about 4 billion in the hosted compiler | Needs only a handful of examples, and the adapter is built in about one minute |
| Qwen3-0.6B base model, zero-shot and few-shot [45] | The same small LLM with prompting only | 596.0 million, none trained | Control conditions showing what fine-tuning or compiling adds |

Rule-based systems were not included because they require hand-written patterns for every category. GPT-4-class models were not re-run; their published results [1][17] serve as a reference. All Qwen-based methods run on the same quantised Qwen3-0.6B model file (Q6_K GGUF format) with llama.cpp on the Apple GPU, use greedy decoding and receive the same JSON prompt format. This base model has 596.0 million parameters (28 transformer layers with a hidden size of 1,024, with the input and output embeddings shared). In the zero-shot and few-shot controls it is used as is, without any training. Differences between the Qwen-based methods therefore result only from how the task knowledge is provided to the model.

#### 3.2.2. BERT tagger

We implement the attribute-as-query tagger described in Section 2.4.1. Every pair of product and attribute becomes one input sequence of the form "[CLS] attribute [SEP] product text [SEP]", the product tokens are labelled with BIO tags, and an attribute without a value receives only O tags. The backbone is bert-base-uncased [44], a 12-layer encoder with a hidden size of 768, topped by a linear classification layer over the three BIO labels. The resulting tagger has about 109 million parameters (108.9 million, of which only 2,307 belong to the classification layer), and all of them are updated during fine-tuning. The model is fine-tuned with a learning rate of 3e-5 for five epochs with early stopping on the development-set micro-F1. The prediction is the contiguous span with the highest confidence, or "n/a" when no span is found. For the longer WDC-PAVE inputs, the maximum sequence length is 512 tokens with sliding windows (stride of 128 tokens), so no text is truncated. Because a tagger can only copy spans from the input, BERT is followed by a deterministic rule-based normaliser for the normalised target. The normaliser consists of unit-conversion and string rules together with lookup tables built only from the training data. For a fair comparison, the same normaliser is also applied to the extraction output of every other method, so each generative method is evaluated on the normalised target in two ways: normalising the values itself, and extracting the values and passing them through the rules.

#### 3.2.3. Qwen3-0.6B with LoRA

We apply LoRA (Section 2.4.2) to all attention and feed-forward projections of Qwen3-0.6B [45], with rank 16, scaling factor 32, dropout 0.05, a learning rate of 2e-4 and three epochs. The resulting adapter has 10.1 million trainable parameters, which is 1.7% of the 596.0 million parameters of the frozen base model. The model is trained with supervised fine-tuning on the zero-shot prompt, where the target is a JSON object containing every attribute in the schema with either its value or "n/a". The loss is computed on the answer tokens only. The trained adapter is converted to the GGUF format and loaded on top of the shared quantised base model.

#### 3.2.4. Program-as-Weights (PAW)

We use the compiler hosted by the PAW service (Section 2.4.3), a model with about 4 billion parameters that reads a specification and produces two components for a frozen Qwen3-0.6B interpreter (596.0 million parameters). The first is a LoRA adapter of rank 64 on all attention and feed-forward projections, with 40.4 million parameters (6.8% of the interpreter). The second is a pseudo-program prefix of 64 positions that is stored as a key-value cache. At inference time, the input is little more than the product text (about 37 prompt tokens, compared with about 641 tokens for few-shot prompting), so the instructions do not have to be processed again for every product. We wrote one specification per category containing the task description, the attribute list, the output format rule and three to four labelled examples, which are the same 35 examples used by the few-shot control. Compiling all ten OA-Mine programs took 63 seconds in total, without any gradient training on our side. PAW is therefore a few-example method rather than a zero-data method.

Listing 1 shows the specification compiled for the Shoes category of OA-Mine. It states the task, lists the category's attributes in a fixed order, defines the JSON output format and the "n/a" rule, and gives labelled examples. Only one of the four examples is shown here; the others follow the same format.

Listing 1. PAW specification for the OA-Mine Shoes category (shortened to one example).

```text
Extract attribute values from an e-commerce product title.
Category: Shoes
Attributes (in order): ["Brand", "Model name", "Gender", "Color", "Size", "Shoe type", "Material", "Sport", "Age", "Closure", "Waterproof"]
Return exactly one JSON object whose keys are all of the attributes above, in the same order. Each value is the attribute value as written in the title. If the title does not mention an attribute, its value must be exactly "n/a" (not "unknown", not a guess). Output only the JSON object.

Input: one product title.

Examples:

Input: Eastland Women's Classic II Penny Loafer, Tan Leather, 6 M US
Output: {"Brand": "Eastland", "Model name": "Classic II", "Gender": "Women's", "Color": "Tan", "Size": "6 M US", "Shoe type": "Penny Loafer", "Material": "Leather", "Sport": "n/a", "Age": "n/a", "Closure": "n/a", "Waterproof": "n/a"}
```

The WDC-PAVE specifications follow the same template with two changes. The input is described as a title and a description, written as "Title: ..." followed by "Description: ...", and values may be taken from either part. For the normalisation target, a separate set of five programs is compiled from specifications that ask the model to normalise the extracted values. These specifications add a list of normalisation rules for each category. For the Jewelry category, for example, the product type must be one of five fixed classes ("Bracelets", "Earrings", "Miscellaneous", "Necklace/Chain" or "Rings/Bands"), the brand must be written in upper case, and the model number must keep only letters and digits.

### 3.3. Datasets

The first dataset, OA-Mine, contains short product titles. We use the human-annotated OA-Mine subset [12] released with ExtractGPT [1], which consists of Amazon product titles in ten categories with 8 to 15 attributes per category (51 distinct attribute names). It has 1,452 training products, of which 1,306 are used for training and 146 form a fixed development split, and 491 test products with 2,451 gold attribute-value pairs. A typical title is "Ellie Shoes Women's 8400, Red Patent, 14 M US", labelled with the brand "Ellie Shoes", the gender "Women's", the colour "Red Patent" and the size "14 M US". Every test value appears verbatim in its title, so on this dataset the task is pure span selection.

The second dataset, WDC-PAVE [17], contains longer inputs and a normalisation target. It consists of product offers from 59 web shops in five categories (computers, grocery, home and garden, jewellery, and office products), with 70 attributes and manually verified labels. The input is the title together with the description, which is about three to four times longer than a title alone (median of 116 and maximum of 336 Qwen tokens). The dataset has 1,066 training products (959 for training and 107 for development) and 354 test products. Each product has two targets: an extraction target, which is the value as written in the text, and a normalisation target, which is a unified form for 37 of the attributes. For example, "HP" is normalised to "Hewlett-Packard", "35/70GB" to "35/70 Gigabytes" and a rotational speed of "10K" to "10000".

### 3.4. Evaluation

The methods are compared on effectiveness and efficiency using the metrics in Table 3. All runs used a single Apple M4 laptop with 16 GB of memory, with exactly one test run per method.

Table 3. Evaluation metrics.

| Dimension | Metric | Definition |
|---|---|---|
| Effectiveness | Precision | Number of correct predictions divided by all predictions (see the note below) |
| Effectiveness | Recall | Number of correct predictions divided by all gold values (see the note below) |
| Effectiveness | F1 (primary metric) | Harmonic mean of precision and recall, using exact match after light text cleaning; case-sensitive for WDC-PAVE, following the official evaluator |
| Efficiency | Latency | Median time per product at batch size one, excluding warm-up products |
| Efficiency | Throughput | Number of products processed per second |
| Efficiency | Training or setup time | Time to fine-tune the model, or to compile the PAW programs |

Note on counting correct and wrong predictions. Every attribute in the schema of a product is scored once, by comparing the predicted value with the gold value, where "n/a" means that the attribute has no value for this product. Each comparison has one of five outcomes:

| Gold value | Prediction | Outcome | Counted in precision | Counted in recall |
|---|---|---|---|---|
| A value | The same value (exact match) | Correct | Yes, as correct | Yes, as correct |
| A value | A different value | Wrong | Yes, as wrong | Yes, as not found |
| A value | "n/a" | Missed | No | Yes, as not found |
| "n/a" | A value | Hallucinated (a type of wrong prediction) | Yes, as wrong | No |
| "n/a" | "n/a" | Correctly empty | No | No |

Precision is therefore the number of correct predictions divided by the number of correct, wrong and hallucinated predictions, and recall is the number of correct predictions divided by the number of correct, wrong and missed values. A hallucination lowers precision only, while a missed value lowers recall only. For OA-Mine, following ExtractGPT [1], attributes without a gold value are not scored, so hallucinations do not occur in its scores.

## 4. Experimental results

Table 4 summarises the results on both datasets.

Table 4. F1 (exact match) and median latency per product (batch size one) on the test sets.

| Method | OA-Mine F1 | WDC-PAVE extraction F1 | WDC-PAVE normalised F1, extraction with rules | Median latency, OA-Mine (ms) | Median latency, WDC-PAVE (ms) |
|---|---|---|---|---|---|
| BERT tagger | 0.805 | 0.854 | 0.850 | 114 | 239 |
| Qwen3-0.6B with LoRA | 0.786 | 0.871 | 0.841 | 890 | 1,540 |
| PAW | 0.666 | 0.695 | 0.691 | 971 | 1,712 |
| Qwen3-0.6B base, few-shot | 0.586 | 0.593 | 0.602 | 963 | 1,989 |
| Qwen3-0.6B base, zero-shot | 0.444 | 0.386 | 0.423 | 932 | 1,317 |

The key findings are summarised below; each is examined in detail in the following sections.

First, the overall ranking is similar on both datasets. The BERT tagger and the LoRA model reach almost the same F1, followed by PAW, the few-shot base model and the zero-shot base model. At this level, the results differ from the common view that LLMs clearly outperform encoder-based taggers [1][17], which is explained by properties of the two benchmarks that favour a span tagger (Section 4.4).

Second, the similar overall scores hide a difference on values that do not appear in the training data. On the longer WDC-PAVE texts, the LoRA model recovers clearly more of these unseen values than BERT, which reveals the main weakness of a tagger compared with an LLM: it relies more on values it has already seen (Section 4.3). On the short OA-Mine titles, the two models are tied on unseen values.

Third, BERT is six to eight times faster per product than any of the Qwen-based methods, whose speed is limited by token-by-token generation rather than by how the task knowledge is provided (Sections 4.1 and 4.2).

Fourth, the LLM is clearly better when labelled data is scarce: with only 35 training products, the LoRA model reaches an F1 of 0.613 while BERT fails completely (Section 4.1).

Finally, normalisation is best handled by combining models with rules. Applying a simple rule-based normaliser to the extracted values strongly improves PAW and the base models, while the fine-tuned LLM is better than the rules at mapping values to broader classes (Section 4.2).

### 4.1. Detailed results on OA-Mine

Table 5. Results on the OA-Mine test set (491 products).

| Method | Precision | Recall | F1 | Median latency (ms) | Throughput (products per second) | Training or setup time |
|---|---|---|---|---|---|---|
| BERT tagger | 0.831 | 0.780 | 0.805 | 114 | 8.2 | 1,100 s training |
| Qwen3-0.6B with LoRA | 0.815 | 0.758 | 0.786 | 890 | 1.1 | 3,542 s training |
| PAW | 0.695 | 0.639 | 0.666 | 971 | 0.99 | 63 s compilation |
| Qwen3-0.6B base, few-shot | 0.627 | 0.550 | 0.586 | 963 | 1.0 | none |
| Qwen3-0.6B base, zero-shot | 0.454 | 0.435 | 0.444 | 932 | 1.0 | none |

Table 6. F1 on the OA-Mine test set as a function of the number of training products.

| Training products | BERT | Qwen3-0.6B with LoRA |
|---|---|---|
| 35 | 0.000 | 0.613 |
| 260 | 0.638 | 0.698 |
| 1,306 | 0.805 | 0.786 |

![Learning curve](figures/learning_curve.png)

On short titles, the BERT tagger is the best choice. It achieves the highest F1 and is about eight times faster than the LoRA model at batch size one; with a batch size of 64 it processes 33 products per second. The LoRA model is close in accuracy (a difference of 0.019 F1), but it requires three times more training time and eight times more time per product. Its main advantage appears when labelled data is scarce: with only 35 training products, the LoRA model reaches an F1 of 0.613, whereas BERT fails to learn the task (F1 of 0.000).

PAW improves on few-shot prompting by 0.08 F1 with one minute of compilation and no training. It outperforms the LoRA model trained on 35 products but not the one trained on 260 products, and it remains 0.12 F1 below the fully trained LoRA model. On WDC-PAVE the gap is even larger (0.695 against 0.871 for extraction). Although PAW is reported to outperform direct prompting of Qwen3-32B on its own synthetic benchmark [43], on real product data it is only moderately better than simply prompting the same 0.6B model with the same examples, and far from a fine-tuned model. Its compiler, trained on general GPT-generated tasks, therefore does not transfer well to product attribute extraction. Finally, all Qwen-based setups process about one product per second at batch size one, regardless of the method, which shows that speed is determined by decoding rather than by how the task knowledge is provided. Batching improves throughput: the LoRA model served with batching reaches 3.6 products per second.

![Accuracy against speed](figures/pareto.png)

### 4.2. Detailed results on WDC-PAVE

Table 7. Results on the WDC-PAVE test set (354 products).

| Method | Extraction F1 | Normalised F1, model normalises | Normalised F1, extraction with rules | Median latency (ms) | Throughput (products per second) |
|---|---|---|---|---|---|
| BERT tagger | 0.854 | not applicable | 0.850 | 239 | 4.1 |
| Qwen3-0.6B with LoRA | 0.871 | 0.847 | 0.841 | 1,540 | 0.66 |
| PAW | 0.695 | 0.529 | 0.691 | 1,712 | 0.59 |
| Qwen3-0.6B base, few-shot | 0.593 | 0.443 | 0.602 | 1,989 | 0.52 |
| Qwen3-0.6B base, zero-shot | 0.386 | 0.201 | 0.423 | 1,317 | 0.78 |

Table 8. Normalised F1 on WDC-PAVE by type of normalisation, comparing the LoRA model normalising by itself with the rule-based normaliser applied to LoRA and BERT extractions.

| Normalisation type | LoRA, model normalises | LoRA, extraction with rules | BERT, extraction with rules |
|---|---|---|---|
| Generalisation | 0.843 | 0.689 | 0.708 |
| Name expansion | 0.938 | 0.945 | 0.945 |
| String wrangling | 0.956 | 0.952 | 0.959 |
| Unit conversion | 0.564 | 0.782 | 0.796 |

![Latency against input length](figures/wdc_latency_vs_tokens.png)

On extraction from longer texts, the LoRA model is slightly ahead of BERT (0.871 compared with 0.854), which reverses the order observed on OA-Mine, although the difference is small. Both models remain below the published GPT-4 result on WDC-PAVE of about 0.91 [17], but they are far smaller models that run locally on a laptop.

When the models have to produce normalised values themselves, PAW and the prompted base models lose between 0.15 and 0.19 F1 compared with extraction, because they have to guess the target forms used in the dataset (such as "Gigabytes"). Applying the rule-based normaliser to their extraction output removes most of this loss: PAW rises from 0.529 to 0.691, the few-shot base model from 0.443 to 0.602 and the zero-shot base model from 0.201 to 0.423. For these methods, extraction followed by rules is clearly the better design.

For the fine-tuned models the picture is more balanced. With the same rules applied to both, BERT (0.850) is slightly ahead of the LoRA model (0.841), and the LoRA model normalising by itself (0.847) lies in between, so all three are within 0.01 F1. Table 8 shows that the LoRA model and the rules are good at different types of normalisation. The LoRA model is much better at generalisation, i.e. mapping a value to a broader class such as "Ink Cartridge" to "Printing, Copying, Laminating" (0.843 against 0.689), because the rules can only map values that occur in their lookup tables. The rules are much better at unit conversion (0.782 against 0.564), because converting and rounding a measurement is exact arithmetic for a rule but difficult for a 0.6B model generating token by token. A hybrid that uses rules for unit conversion and the LLM for generalisation would therefore likely outperform both.

Longer inputs increase latency but slightly improve accuracy. Every method is slower than on OA-Mine; the median latency of BERT rises from 114 to 239 ms and that of the LoRA model from 890 to 1,540 ms. The fine-tuned and compiled models gain slightly on the longest inputs; the F1 of the LoRA model, for example, increases from 0.854 on the shortest quarter of the inputs to 0.893 on the longest quarter. Latency barely changes with input length, which confirms that generating the output dominates the processing time.

### 4.3. Values seen and not seen in training

A common argument for LLMs is that taggers "struggle with unseen attribute values" [1]. To test this, each test value was labelled as seen if the same category, attribute and value occur in the training data, and as unseen otherwise, and recall was computed for each group. Unseen values make up 43% of the OA-Mine test values, 39% of the WDC-PAVE extraction values and 29% of the WDC-PAVE normalised values.

![Recall on seen and unseen values, OA-Mine](figures/oa_mine_seen_unseen.png)

On OA-Mine, all methods find unseen values harder, and the fine-tuned models lose the most, since they partly rely on memorised values. On unseen values, however, BERT and the LoRA model are tied, so BERT's overall lead comes only from the seen values.

![Recall on seen and unseen values, WDC-PAVE](figures/wdc_seen_unseen.png)

On WDC-PAVE extraction, the fine-tuned models are equal on seen values, but the LoRA model is clearly better on unseen values (0.80 against 0.75). This is the pattern predicted by [1], and it explains why the LoRA model leads on WDC-PAVE extraction but not on OA-Mine.

From extraction to the normalised target with rules, recall on seen values falls while recall on unseen values rises, so the gap between the groups almost disappears. The reason is that the groups change. The values that remain unseen after normalisation are mostly codes and measurements (67%), which the rules convert exactly whether or not they occurred in training. The seen group now includes the generalisation values, which the rules can map only through their lookup tables. The LoRA model remains ahead of BERT on unseen values (0.85 against 0.82).

Overall, the claim that LLMs handle unseen values better holds on the longer and more varied WDC-PAVE texts but not on the short OA-Mine titles, and for a 0.6B model the advantage is modest.

### 4.4. Why the BERT tagger performs well on these datasets

Several properties of the two benchmarks favour a fine-tuned span tagger, and they explain why BERT matches a fine-tuned LLM here even though the literature reports clear gains for LLMs.

First, the values are copied from the text. In OA-Mine, every one of the 2,451 test values appears verbatim in its title, and in WDC-PAVE 2,306 of the 2,309 extraction values (99.9%) appear verbatim in the title or the description. The task is therefore span selection, which is exactly what a tagger is designed for. A tagger can only return text that is present in the input, so it cannot paraphrase or invent a value, whereas a generative model can produce values that are slightly reworded and therefore counted as wrong under exact match.

Second, the attribute sets are small, fixed and shared between training and test. Each category has between 8 and 15 attributes in OA-Mine, and the same 70 category-attribute pairs are used throughout WDC-PAVE. The main weakness of a tagger, namely that it needs labelled examples for every attribute and cannot handle attributes outside its label set [26], is therefore never tested.

Third, enough labelled data is available. BERT was trained on 1,306 OA-Mine products and 959 WDC-PAVE products, so every attribute has many examples. Most LLM results in the literature are zero-shot or few-shot [1][17], and our learning curve shows that the advantage of the LLM is large precisely in that setting: with 35 training products, BERT reaches an F1 of 0.000 and the LoRA model 0.613.

Fourth, the inputs are short and in a single language. OA-Mine titles have a median length of about 30 tokens, and even the WDC-PAVE titles with descriptions stay below 336 tokens, so BERT reads the whole input in one pass without truncation. Multilingual catalogues, very long descriptions and noisy text, which are typical motivations for LLMs in industry [27], do not occur in these benchmarks.

Fifth, the LLM in our experiment is small. With 0.6 billion parameters, Qwen3-0.6B has far less general knowledge than the GPT-4-class models for which the literature reports gains of 5 to 10 F1 points over pre-trained language model baselines [1][17].

Finally, normalisation in WDC-PAVE follows a fixed set of conventions that simple rules can capture. Unit conversion and the formatting of codes, which make up most of the normalised values, are deterministic transformations, and a tagger combined with such rules matches the fine-tuned LLM (Table 7). The LLM is clearly better only on generalisation, where values must be mapped to broader classes that the rules cannot cover (Table 8).

The seen and unseen analysis in Section 4.3 supports this explanation: on OA-Mine, BERT matches the LLM even on values it never saw in training, whereas on the longer and more varied WDC-PAVE texts the LLM starts to generalise better. The advantage of LLMs is therefore expected to grow on data with implicit or non-copyable values, open or changing attribute sets, little labelled data, or multiple languages [1][20][26][27].

## 5. Summary

When a few hundred labelled products are available, the most effective and efficient method in our experiments is a supervised BERT tagger combined with simple rules for normalisation. It is within 0.02 F1 of a LoRA-tuned Qwen3-0.6B on both datasets, performs best on two of the three tasks, and is six to eight times faster per product. As explained in Section 4.4, this result depends on properties of the benchmarks, namely values copied verbatim from short texts, small fixed attribute sets and sufficient labelled data, and should not be generalised to catalogues without these properties. Rule-based normalisation also helps the LLM-based methods considerably, and the fine-tuned LLM and the rules turn out to be complementary: the LLM is better at mapping values to broader classes, while rules are better at unit conversion.

A small fine-tuned LLM is the better choice when labelled data is scarce (an F1 of 0.613 compared with 0.000 for BERT when trained on 35 products) or when values must be generated rather than copied, and it is the most accurate method for extraction from longer texts, where it also generalises better than BERT to values not seen in training. PAW produces a model from a text specification and a few examples in about one minute, but our results show that it does not work well for this type of task. Despite the strong results reported on its synthetic, GPT-generated benchmark, it stays 0.12 to 0.18 F1 below the fine-tuned LoRA model on both datasets, improves only moderately on few-shot prompting of the same base model, and normalises values poorly by itself (0.529 F1, rising to 0.691 with rules). Its usefulness is therefore limited to quick prototypes for new categories, and good performance on general synthetic tasks should not be taken as evidence of good performance on real product data. Prompting a small base model is not competitive, and its long few-shot prompts make it the slowest option on the longer WDC-PAVE inputs. Scaling LLM-based extraction further requires the techniques described in Section 2.3, namely batching, parallel decoding, cascades from a cheap tagger to an LLM, and the use of large LLMs to create training data rather than to process every product.

This study has several limitations. The most important one is that all experiments were run on a single laptop (Apple M4 with 16 GB of memory) instead of a GPU server. This constrained the experiment in three ways. First, it limited the size of the LLM: a 0.6B model was the largest that could be fine-tuned and served comfortably in 16 GB of memory, so larger open models (for example 7B to 8B parameters), which are expected to generalise better, were not tested. Second, the efficiency results reflect laptop inference with llama.cpp at batch size one, whereas production systems use GPU servers with high-throughput engines such as vLLM, large batches and parallel decoding [24][42]. These techniques benefit token-by-token generation much more than a single encoder pass, so the speed gap between BERT and the LLM-based methods would likely be smaller on server hardware. Absolute latency and throughput therefore depend on this hardware, and only the relative differences between methods should be generalised. Third, training was slow on the laptop (about one hour for the LoRA model), which allowed only one run per method without repeated seeds or hyperparameter searches. Beyond the hardware, the WDC-PAVE dataset only includes offers whose descriptions are at most 1,000 characters (median of about 250 characters in our data), so the results do not cover products with long descriptions. Finally, GPT-4-class models were not re-run; their results are taken from the original papers.

## References

[1] A. Brinkmann, R. Shraga, C. Bizer. ExtractGPT: Exploring the Potential of Large Language Models for Product Attribute Value Extraction. arXiv:2310.12537.

[2] R. Ghani et al. Text Mining for Product Attribute Extraction. SIGKDD Explorations, 2006.

[3] D. Putthividhya, J. Hu. Bootstrapped Named Entity Recognition for Product Attribute Extraction. EMNLP 2011 (ACL Anthology D11-1144).

[4] G. Zheng et al. OpenTag: Open Attribute Value Extraction from Product Profiles. KDD 2018, doi:10.1145/3219819.3219839, arXiv:1806.01264.

[5] H. Xu et al. Scaling up Open Tagging from Tens to Thousands: Comprehension Empowered Attribute Value Extraction from Product Title (SU-OpenTag, AE-110K). ACL 2019, doi:10.18653/v1/p19-1514.

[6] Q. Wang et al. Learning to Extract Attribute Value from Product via Question Answering: A Multi-task Approach (AVEQA). KDD 2020, doi:10.1145/3394486.3403047.

[7] G. Karamanolakis, J. Ma, X. L. Dong. TXtract: Taxonomy-Aware Knowledge Extraction for Thousands of Product Categories. ACL 2020, doi:10.18653/v1/2020.acl-main.751.

[8] T. Zhu et al. Multimodal Joint Attribute Prediction and Value Extraction for E-commerce Product (M-JAVE). EMNLP 2020, doi:10.18653/v1/2020.emnlp-main.166.

[9] J. Yan et al. AdaTag: Multi-Attribute Value Extraction from Product Profiles with Adaptive Decoding. ACL 2021, doi:10.18653/v1/2021.acl-long.362.

[10] D. Zhang et al. QUEACO: Borrowing Treasures from Weakly-labeled Behavior Data for Query Attribute Value Extraction. CIKM 2021, arXiv:2108.08468.

[11] L. Yang et al. MAVE: A Product Dataset for Multi-source Attribute Value Extraction. WSDM 2022, doi:10.1145/3488560.3498377.

[12] X. Zhang et al. OA-Mine: Open-World Attribute Mining for E-Commerce Products with Weak Supervision. WWW 2022, doi:10.1145/3485447.3512035.

[13] K. Shinzato et al. Simple and Effective Knowledge-Driven Query Expansion for QA-Based Product Attribute Extraction. ACL 2022, arXiv:2206.14264.

[14] K. Roy et al. Exploring Generative Models for Joint Attribute Value Extraction from Product Titles. arXiv:2208.07130.

[15] K. Shinzato et al. A Unified Generative Approach to Product Attribute-Value Identification. Findings of ACL 2023, doi:10.18653/v1/2023.findings-acl.413.

[16] Generative attribute-value extraction, EMNLP 2023 Industry Track, doi:10.18653/v1/2023.emnlp-industry.55.

[17] A. Brinkmann et al. Using LLMs for the Extraction and Normalization of Product Attribute Values (WDC-PAVE). ADBIS 2024, arXiv:2403.02130.

[18] C. Fang et al. LLM-Ensemble: Optimal Large Language Model Ensemble Method for E-commerce Product Attribute Value Extraction. SIGIR 2024 Industry, arXiv:2403.00863.

[19] Exploring Large Language Models for Product Attribute Value Identification. arXiv:2409.12695.

[20] ImplicitAVE: An Open-Source Dataset and Multimodal LLMs Benchmark for Implicit Attribute Value Extraction. Findings of ACL 2024, arXiv:2404.15592.

[21] EIVEN: Efficient Implicit Attribute Value Extraction using Multimodal LLM. arXiv:2404.08886.

[22] EAVE: efficient attribute value extraction. arXiv:2406.06839.

[23] A. Brinkmann, C. Bizer. Self-Refinement Strategies for LLM-based Product Attribute Value Extraction. arXiv:2501.01237.

[24] Hyper-Parallel Decoding for attribute value extraction (Amazon). arXiv:2604.26209.

[25] Scaling attribute value extraction with parallel decoding. AKBC 2026, arXiv:2609.09716.

[26] Hybrid generative–tagging decoding for attribute value extraction. EMNLP 2026 Industry, arXiv:2610.21329.

[27] SynthAVE: synthetic training data for attribute value extraction. arXiv:2607.07469.

[28] Beyond Exact Match: evaluation of attribute value extraction on MAVE. arXiv:2607.22949.

[29] W. Zhou et al. UniversalNER: Targeted Distillation from Large Language Models for Open Named Entity Recognition. arXiv:2308.03279.

[30] L. Peng et al. MetaIE: Distilling a Meta Model from LLM for All Kinds of Information Extraction Tasks. arXiv:2404.00457.

[31] C.-Y. Hsieh et al. Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes. Findings of ACL 2023, arXiv:2305.02301.

[32] E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.

[33] T. Dettmers et al. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023, arXiv:2305.14314.

[34] Trans-LoRA: Towards Data-free Transferable Parameter Efficient Finetuning. arXiv:2405.17258.

[35] LoRA-X: Bridging Foundation Models with Training-Free Cross-Model Adaptation. ICLR 2025, arXiv:2501.16559.

[36] Cross-LoRA: A Data-Free LoRA Transfer Framework across Heterogeneous LLMs. arXiv:2508.05232.

[37] TiTok: LoRA transplantation via token-level knowledge transfer. ICLR 2026, arXiv:2510.04682.

[38] L. Chen, M. Zaharia, J. Zou. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. arXiv:2305.05176.

[39] Agreement-based cascading for efficient inference. arXiv:2407.02348.

[40] Early-abstention model cascades. arXiv:2502.09054.

[41] Conformal model cascades. arXiv:2607.25018.

[42] W. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM). SOSP 2023, arXiv:2309.06180.

[43] W. Zhang, L. Hotsko, W. Kim, P. Nie, S. Shieber, Y. Deng. Program-as-Weights: A Programming Paradigm for Fuzzy Functions. NeurIPS 2026, arXiv:2607.02512; SDK programasweights 0.4.14.

[44] J. Devlin et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019, arXiv:1810.04805.

[45] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388.

[46] J. Phang, Y. Mao, P. He, W. Chen. HyperTuning: Toward Adapting Large Language Models without Back-propagation. ICML 2023, arXiv:2211.12485.

[47] R. Charakorn, E. Cetin, Y. Tang, R. T. Lange. Text-to-LoRA: Instant Transformer Adaption. ICML 2025, arXiv:2506.06105.

[48] L. A. Ramshaw, M. P. Marcus. Text Chunking using Transformation-Based Learning. Third Workshop on Very Large Corpora, 1995, arXiv:cmp-lg/9505040.

[49] A. Vaswani et al. Attention Is All You Need. NeurIPS 2017, arXiv:1706.03762.

[50] N. Houlsby et al. Parameter-Efficient Transfer Learning for NLP. ICML 2019, arXiv:1902.00751.

[51] X. L. Li, P. Liang. Prefix-Tuning: Optimizing Continuous Prompts for Generation. ACL 2021, arXiv:2101.00190.

[52] A. Aghajanyan, L. Zettlemoyer, S. Gupta. Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning. ACL 2021, arXiv:2012.13255.

[53] D. Ha, A. Dai, Q. V. Le. HyperNetworks. ICLR 2017, arXiv:1609.09106.

[54] T. B. Brown et al. Language Models are Few-Shot Learners (GPT-3). NeurIPS 2020, arXiv:2005.14165.
