# Archive

An earlier modular design and its working notes, kept for reference. Nothing in
`src/` imports these files, and they are not tested or maintained.

- `CONTRACT.md`: the design notes, written for several parallel Claude sessions.
- `needle_index.py`, `retrieval.py`: the modules that design produced. The dev-set
  checks now use `qa_agent.load_source_pages`, the same parser `answer()` uses.

To run them, copy them back into `src/`.
