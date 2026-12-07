Issues and challenges encountered:

Environment and API integration ->
* Intergration:
The hardest part was integrating the different pieces together. When thinking each works separatly, putting them together still raised issues related to the outputs of each.

* Model used:
The gpt-3.5-turbo model is shurt in October 2026 -> userd gpt-4o-mini instead

* Endpoint:
Vocareum key only works with openai.vocareum.com/v1, and I have used first multiple keys (OPEN_API_KEY_VOC, CHROMA_OPENAI_API_KEY..), I have removed all keys and used only the VOC key set in environment.

Embedding pipeline ->
* indexing time:
~17000 chunks at one API call each, took long time (about 2hours). Future work: batching instead of single calls.

* Chunk boundries:
fixed-size cut split sentences in the middle, cutting at paragraph or sentence break solved the problem instead.

ChromaDB and retrieval ->
* API pitfalls: settings, had to be setting()
query_text, had to be query_texts.

* Duplicate chunk text: overlapping chunks returned nearly-identical text, so results are sorted and deduplicated.


Note: Generative AI tools has been used for this project to create and review some functions, or ask to check bugs and possible improvements.