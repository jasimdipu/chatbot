from pydantic import BaseModel


class ConversationRequest(BaseModel):
    query:str
    user_session_id:str
    goal:str = "you are an intelligent agent"
    top_n:int = 10
    language:str = "english"
    platform:str
    company_description:str =""
    customer_name:str = ""
    customer_email:str = ""
    bot_name:str = ""
    sent_time:str = ""
    reply_to_message_id:str = ""
    active_model:str = "gpt"
