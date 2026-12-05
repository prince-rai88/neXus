

def generate_response(model_name, query):
    return {
        "model_name": model_name,
        "query": query,
        "response": f"Processed request for model '{model_name}' with query '{query}'"
    }