from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def hello():
    return {"message" : "Hello to the world"}

@app.get("/about")
def about():
    return  {"message" : "n8n is an ai automation platform that helps to make workflows"}

