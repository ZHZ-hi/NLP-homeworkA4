# Semantic Analysis Web Application Specification

## Project Overview
- **Project Name**: Semantic Analysis System (WSD & SRL)
- **Type**: Interactive Web Application
- **Core Functionality**: A multi-tab Streamlit application implementing Word Sense Disambiguation (WSD) and Semantic Role Labeling (SRL) for NLP analysis
- **Target Users**: NLP students and researchers exploring semantic analysis techniques

## Technical Stack
- **Framework**: Python Streamlit
- **NLP Libraries**: NLTK (WSD Lesk), spaCy (SRL/Dependency Parsing), Hugging Face Transformers (BERT embeddings)
- **Python Version**: 3.9.21

---

## Module 1: Word Sense Disambiguation (WSD) - Tab 1

### Layout
- Page title: "词义消歧 (Word Sense Disambiguation)"
- Two-column layout for inputs
- Two sections for outputs (Lesk vs BERT)

### Input Section
1. **Sentence 1 Input**: Text input for sentence containing polysemous word
   - Default: "I went to the bank to deposit my money."
2. **Target Word Input**: Text input for the polysemous word to analyze
   - Default: "bank"
3. **Sentence 2 Input**: Text input for comparison sentence
   - Default: "I sat by the river bank."

### Output Section

#### 1. Lesk Algorithm Results
- **Algorithm**: `nltk.wsd.lesk()`
- **Output Display**:
  - Predicted Synset (e.g., `bank.n.01` - financial institution)
  - WordNet Definition (e.g., "a container... or "a financial institution...")
  - All synsets for the target word in WordNet

#### 2. BERT Contextual Embedding
- **Model**: `bert-base-uncased` from Hugging Face
- **Extraction Method**:
  1. Tokenize sentence with BERT tokenizer
  2. Find target word subword tokens
  3. Extract hidden states from BERT
  4. Average subword token embeddings to get word embedding
- **Output**: Display shape of embedding vector

#### 3. Similarity Comparison
- Extract BERT embeddings for target word in both sentences
- Calculate **cosine similarity** between the two embeddings
- Display similarity score (0-1 range)

---

## Module 2: Semantic Role Labeling (SRL) - Tab 2

### Layout
- Page title: "语义角色标注 (Semantic Role Labeling)"
- Input section with default sentence
- Results table for extracted roles
- Dependency visualization at bottom

### Input Section
- **Sentence Input**: Single text input
- Default: "Apple is manufacturing new smartphones in China this year."

### SRL Extraction Logic (Heuristic Rules)

Using spaCy `en_core_web_sm` for dependency parsing:

| Dependency | SRL Role | Description |
|------------|----------|-------------|
| nsubj | A0 (Agent) | Subject/Agent performing action |
| ROOT/VERB | Predicate | Main verb/action |
| dobj | A1 (Patient) | Direct object/Patient |
| prep + pobj | AM-LOC | Location modifier |
| det | - | Determiner (skip) |
| amod | AM (Modifier) | Adjectival modifier |

### Heuristic Extraction Rules
1. Identify **Predicate**: Find ROOT token; if no ROOT verb, find main VERB
2. Extract **A0 (Agent)**: Find `nsubj` dependent of predicate
3. Extract **A1 (Patient)**: Find `dobj` dependent of predicate
4. Extract **AM-LOC**: Find `prep` tokens with `pobj` dependents (filter location words: "in", "at", "by", "on")
5. Extract **AM-TMP**: Find `npadvmod` or TIME entities (year, day, month patterns)

### Output Display
1. **Role Table** (st.markdown table):
   ```
   | Role  | Text      | Description |
   |-------|-----------|-------------|
   | A0    | Apple     | Agent       |
   | V     | manufacturing | Predicate |
   | A1    | new smartphones | Patient |
   | AM-LOC| in China  | Location    |
   | AM-TMP| this year | Time        |
   ```

2. **Dependency Parse Tree**:
   - Use `spacy.displacy.render()` with `style="dep"`
   - Display as HTML in Streamlit

---

## UI/UX Design

### Color Palette
- Primary: #1E88E5 (Blue)
- Secondary: #43A047 (Green)
- Background: #FAFAFA
- Text: #212121
- Accent: #FF7043 (Orange for highlights)

### Typography
- Title: Bold, 24px
- Section headers: Bold, 18px
- Body: Normal, 14px

### Layout
- Two tabs at top for WSD and SRL modules
- Clean card-based sections for each output
- Responsive design with column layouts

---

## Acceptance Criteria

### WSD Module
- [ ] User can input custom sentence and target word
- [ ] Lesk algorithm returns correct WordNet synset and definition
- [ ] BERT embeddings are extracted for the target word
- [ ] Cosine similarity is calculated between embeddings from two sentences
- [ ] Results update immediately on button click

### SRL Module
- [ ] User can input custom sentence
- [ ] spaCy dependency parsing works correctly
- [ ] A0 (Agent) is correctly extracted from nsubj
- [ ] Predicate is correctly identified (ROOT or main VERB)
- [ ] A1 (Patient) is correctly extracted from dobj
- [ ] AM-LOC and AM-TMP are extracted where present
- [ ] Results displayed in clear table format
- [ ] Dependency tree visualization renders correctly

### General
- [ ] Application starts without errors
- [ ] Both tabs function independently
- [ ] All NLP models load correctly
