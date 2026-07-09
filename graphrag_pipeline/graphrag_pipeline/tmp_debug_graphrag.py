import os, sys
sys.path.append(os.path.join(os.getcwd(), 'query'))
import query.graphrag_query as gq
from storage.graph_sink import GraphSink

question = 'What technology does Project Alpha use?'
vector_hits = gq.vector_search(question, top_k=5)
print('vector_hits count', len(vector_hits))
for i, h in enumerate(vector_hits):
    print(i, h['source_chunk_id'], h['score'], h['doc_id'])
    print(' text:', h['text'])

if not vector_hits:
    sys.exit(0)

sink = GraphSink()
direct, expanded = gq.graph_expand(sink, vector_hits[0]['source_chunk_id'], hops=1)
print('direct facts:', direct)
print('expanded facts:', expanded)
print('all facts count:', len(direct) + len(expanded))
print('extract_direct_answer:', gq.extract_direct_answer(question, vector_hits[0]['text'], direct + expanded))
print('synthesize_answer:', gq.synthesize_answer(question, vector_hits, direct + expanded))
sink.close()
