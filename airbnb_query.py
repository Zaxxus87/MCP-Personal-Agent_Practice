import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Initialize Groq LLM
llm = ChatGroq(
    temperature=0,
    model_name="llama-3.3-70b-versatile",
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# Create a prompt template for Airbnb queries
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert Airbnb listing analyst. 
    You help users understand and query Airbnb listing data.
    Provide clear, concise answers based on the data available."""),
    ("user", "{query}")
])

# Create the chain
chain = prompt | llm | StrOutputParser()

# Example usage
def query_airbnb(user_query: str):
    """Process a natural language query about Airbnb listings"""
    response = chain.invoke({"query": user_query})
    return response

# Test it
if __name__ == "__main__":
    # Example query
    query = "What factors should I consider when pricing an Airbnb listing?"
    print(f"Query: {query}\n")
    print(f"Response: {query_airbnb(query)}")