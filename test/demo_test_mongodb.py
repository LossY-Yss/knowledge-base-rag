from pymongo import MongoClient

myClient = MongoClient("mongodb://192.168.150.104:27017/")

dblist = myClient.list_database_names()
if "mydatabase" in dblist:
    print("数据库已存在！")

print(dblist)


