# Member 2 Part A corpus and retrieval handoff

## Corpus and preprocessing

The approved corpus covers U.S. energy markets and electricity. It contains 113 distinct public U.S. Energy Information Administration publications across 86 PDFs and 27 PowerPoint decks, with 2,553 PDF pages and 535 slides. The final build contains 20,056 chunks across 3,288 text, 10,242 table, and 6,526 visual chunks. These chunks cover 1,395 table regions and 3,111 visual regions. A region can produce several chunks. The inventory appendix lists each source, its SHA-256, and its parsed region and chunk counts. [E1 inventory appendix](../eval/results/exp_e1_parsed_inventory.csv) · [E1 totals and checksums](../eval/results/exp_e1_parsed_corpus.json)

PyMuPDF extracts PDF text, ruled grids, and aligned numeric tables. DocLayout-YOLO identifies candidate figures on numbered-figure and scanned pages, and Tesseract extracts text from raster crops. The PowerPoint parser retains editable table cells, cached chart labels and values, grouped diagram labels, and OCR from pictures. All chunks retain a corpus-relative source, a one-based page or slide number, a modality, and a section. Text and long tables use an estimated 512-token ceiling with 64-token overlap available for text windows and row fragments. [Day 2 parser](../src/ingestion/multimodal_parser.py)

Three cases in the team failure analysis guided the final preprocessing. For Q12 and Q18, the CCATS and SEDS tables retain their Markdown rows and add 62 column-labeled row records across the complete two tables. The Middle Atlantic row pairs cement with 5.1 MMmt and ethanol with 0.5 MMmt. The Alabama row pairs coal with 22,850, natural gas with 41,799, and motor gasoline with 25,782 thousand metric tons. For Q28, source-native captions identify figures even when OCR yields noisy labels. The retrieval corpus attaches native figure captions to 56 image chunks. The original team reference for Q28 points to the figures list on page 5, while the actual chart is on PDF page 12. Eight questions have a separate physical-page annotation, including multiple pages where the question names several figures. [Evidence page annotations](../eval/member2_evidence_pages.json)

## E2 embedding comparison and frozen index

The comparison used 15 development questions across the full 113-document corpus. Both candidates used the same chunks, BM25 weights, candidate depth, exact cosine scoring over persisted Chroma vectors, and reciprocal rank fusion. Hashed TF-IDF used 512 dimensions. Latent semantic analysis (LSA) used a 128-dimensional truncated SVD over TF-IDF word and bigram features. A source hit requires the expected document in the top five. An evidence hit requires the expected source, modality, and a verified page. For questions with multiple evidence pages, the per-question results also record the fraction of pages retrieved. [E2 comparison](../eval/results/exp_e2_embedding_comparison.csv) · [Per-question results](../eval/results/exp_e2_per_question.csv) · [Scikit-learn LSA reference](https://scikit-learn.org/stable/modules/decomposition.html#truncated-singular-value-decomposition-and-latent-semantic-analysis)

| Embedding | Source Recall@5 | Source MRR@5 | Evidence Recall@5 | Evidence MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| Hashed TF-IDF | 86.7% | 0.833 | 26.7% | 0.267 |
| LSA | 80.0% | 0.800 | 40.0% | 0.367 |

LSA won on evidence Recall@5 and evidence MRR@5, the criteria selected for page-level citations. It retrieved matching evidence for six of the 15 development questions, so exact evidence ranking remains a limitation. The winning Chroma collection and fitted encoder are stored together in the local `vectorstore/member2/lsa/` directory. The manifest records the selection rule, dependencies, input hashes, and retrieval settings. [E2 preprocessing and freeze manifest](../eval/results/exp_e2_preprocessing.json)

## Worked multimodal retrieval examples

These demonstrations apply source, modality, and page filters to the frozen index and check the retrieved evidence against the PDF. For Q18, those filters alone ranked several other states higher, so the demonstration also uses Alabama, the row label named in the question. Each trace includes the pipeline's extractive answer, a concise worked answer, and the exact citation.

| Modality | Question | Worked answer and citation |
| --- | --- | --- |
| Text | What does CCATS model and project? | It models capture, transport, and storage of energy-related CO₂ across the United States. `aeo_modeling/aeo2026_ccats_assumptions.pdf`, PDF page 6. |
| Table | What were Alabama's CO₂ emissions from coal, natural gas, and motor gasoline in 2024? | Table CO2.1 gives 22,850 from coal, 41,799 from natural gas, and 25,782 from motor gasoline, in thousand metric tons. `seds_2024/sum_co2_tot.pdf`, PDF page 1. |
| Image | What metric does Figure 2 plot by region in the Battery Storage Market Trends report? | It plots the number of large-scale battery storage installations by region in 2019. `technical_reports/battery_storage_2021.pdf`, PDF page 12. |

[Verified FR2 traces](../eval/results/member2_fr2_examples.json)

## Rebuild and reproducibility

The Colab-compatible notebook opens the selected index, refits the encoder from the exact prepared corpus, builds a new Chroma collection, and compares the ordered top-five chunk IDs across all 30 team questions. The local notebook run matched all 30 rankings. The test split is used here for reproducibility of rankings. The development split alone determines the embedding selection. [Rebuild notebook](../notebooks/Part_A_Member_2_Rebuild.ipynb) · [Rebuild evidence](../eval/results/member2_rebuild.json)

## Individual lessons learned draft

- Preserve table headers and row labels together. A wide table can look searchable as text while still making it difficult to recover the correct value for a state and fuel.
- Give each image crop a source-native caption where available. OCR adds labels and units, and the caption helps locate the exact chart when the crop recognition is noisy.
- Measure document discovery and evidence ranking independently. High source recall can coexist with weak retrieval of the required page or modality.
- Retain the source file hashes, extraction settings, and fitted encoder. A successful rebuild should reproduce the ordered chunks that downstream citations depend on.

## Group demo handoff

Show the E1 inventory totals, open the frozen index, and run the three FR2 examples from the rebuild notebook. The battery storage example shows why a citation should point to the figure page. The Alabama example shows how row metadata keeps the values tied to the requested state.
