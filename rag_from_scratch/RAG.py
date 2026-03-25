import ollama
#loading the dataset
dataset = []
with open('cat_dataset.txt', 'r', encoding='utf-8') as file:
    dataset = file.readlines()
    print(f'Loaded {len(dataset)} documents')
#Implement the vector database
EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'
VECTOR_DB = []
def add_chunk_to_database(chunk):
    embedding = ollama.embed(model = EMBEDDING_MODEL, input= chunk)['embeddings'][0]
    VECTOR_DB.append((chunk,embedding))
for i,chunk in enumerate(dataset):
    add_chunk_to_database(chunk)
    print(f'loaded {len(dataset)} entries')
#Implementing cosine similarity
def cosine_similarity(a,b):
    dot_product = sum([x*y for x,y in zip(a,b)])
    norm_a = sum([x**2 for x in a])**0.5
    norm_b = sum([x**2 for x in b])**0.5
    return dot_product/(norm_a*norm_b)
#implementing the retrieval function
def retrieval(query:str, top_n:int = 3):
    query_embedding = ollama.embed(model = EMBEDDING_MODEL, input = query)['embeddings'][0]
    similarities: list[tuple[str, float]] = []
    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))
    similarities.sort(key=lambda x:x[1], reverse=True)
    return similarities[:top_n]
#generation phase
input_query = input('What is you question?: ')
retrieved_knowledge = retrieval(input_query)
print('Retrieved Knowledge')
for chunk, similarity in retrieved_knowledge:
    print(f'-(similarity :{similarity: .2f}), {chunk}')
instruction_prompt = f'''You are a helpful chatbot.
Use only the following pieces of context to answer the question. Don't make up any new information:
{'\n' .join([f'{chunk}' for chunk, similarity in retrieved_knowledge])}
'''
#now we use ollama to generate the response
stream = ollama.chat(
    model = LANGUAGE_MODEL,
    messages = [
        {'role': 'system', 'content': instruction_prompt},
        {'role': 'user', 'content': input_query}
    ],
    stream = True
)
print('chatbot response')
for chunk in stream:
    print(chunk['message']['content'], end='', flush = True)

    
    
