import os

from modelscope.hub.api import HubApi

YOUR_ACCESS_TOKEN = 'xxxxxx'
api = HubApi()
api.login(YOUR_ACCESS_TOKEN)


owner_name = 'learnai2'
dataset_name = 'video-ai'

api.upload_folder(
    repo_id=f"{owner_name}/{dataset_name}",
    folder_path=os.environ.get("UPLOAD_DIR", "./video"),
    commit_message='upload dataset folder to repo',
    repo_type = 'dataset'
)