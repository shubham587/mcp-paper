
from langchain_community.utilities.sql_database import SQLDatabase
from fastmcp import FastMCP
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool
from typing_extensions import TypedDict, Annotated

from RAG1.single_rag import answer


db = SQLDatabase.from_uri("sqlite:///database_sqlite.db")

mcp = FastMCP('IPL Sql query generator')
llm = ChatOpenAI(name="gpt-3.5-turbo", temperature=0.7)

def get_system_message() -> str:
    dialect = db.dialect
    top_k = 5
    table_info = db.get_table_info()
    system_message = f'''
    Given an input question, create a syntactically correct {dialect} query to
    run to help find the answer. Unless the user specifies in his question a
    specific number of examples they wish to obtain, always limit your query to
    at most {top_k} results. You can order the results by a relevant column to
    return the most interesting examples in the database.

    Never query for all the columns from a specific table, only ask for a the
    few relevant columns given the question.

    Pay attention to use only the column names that you can see in the schema
    description. Be careful to not query for columns that do not exist. Also,
    pay attention to which column is in which table.

    Only use the following tables:
    {table_info}
    '''
    return system_message

def get_user_prompt(query: str) -> str:
    return f'''
    Generate a SQL query for the following question: {query}
    '''

def write_query(system_message, user_message):
    class queryOutput(TypedDict):
        query: Annotated[str, "The generated SQL query"]

    query_prompt = ChatPromptTemplate(messages=[('system', system_message), ('user', user_message)])

    structured_llm = llm.with_structured_output(queryOutput)
    result =  structured_llm | query_prompt 
    print("query output", result)
    query = result['query']
    return query

def execute_query(query):
    """Execute SQL query"""
    execute_query_tool = QuerySQLDatabaseTool(db=db)
    return {'result': execute_query_tool.invoke(query)}

def generate_answer(question, query, answer) -> str:
    prompt = (
        "Given the following user question, corresponding SQL query, "
        "and SQL result, answer the user question.\n\n"
        f"Question: {question}\n"
        f"SQL Query: {query}\n"
        f"SQL Result: {answer}"
    )
    response = llm.invoke(prompt)
    return response
    
def generate_sql_query(question):
    """Generate SQL query from natural language query"""
    system_message = get_system_message()
    user_message = get_user_prompt(question)

    final_query: str = write_query(system_message, user_message)

    result = execute_query(final_query)

    answer = generate_answer(question, final_query, result)
    return answer


@mcp.tool
def query_player_stats(question: str) -> str:
    "Query player stats require question as args will return answer for this question"
    answer = generate_sql_query(question)
    return answer

@mcp.tool
def match_analysis(question: str) -> str:
    "Analyze matches require question as args will return answer for this question"
    answer = generate_sql_query(question)
    return answer

@mcp.tool
def team_performance(question: str) -> str:
    "Performance team require question as args will return answer for this question"
    answer = generate_sql_query(question)
    return answer

@mcp.tool
def player_analysis(question: str) -> str:
    "Analyze players require question as args will return answer for this question"
    answer = generate_sql_query(question)
    return answer

@mcp.tool
def player_match_analysis(question: str) -> str:
    "Analyze player matches"
    answer = generate_sql_query(question)
    return answer

@mcp.tool
def season_compression(question: str) -> str:
    "Season compression require question as args will return answer for this question"
    answer = generate_sql_query(question)
    return answer

@mcp.tool
def head_to_head(question: str):
    "Head to head require question as args will return answer for this question"
    answer = generate_sql_query(question)
    return answer

