import os
import time
import requests
import json
import uuid
from datetime import datetime
from urllib.parse import urlencode
import hashlib
import time
import re

AppId = "xxxx"
AppSecret = "xxxxx"

# 内网网关地址从环境变量读取，不把私有 IP 写进源码
DEEPSEEK_HOST = os.environ.get("DEEPSEEK_HOST", "127.0.0.1:8080")


def sign_test():

    url = f"http://{DEEPSEEK_HOST}/crab/api/aigc/task/bigmodel/deepseek"
    headers = {"Content-Type": "application/json"}

    unique_id = str(uuid.uuid4()).replace('-', '')
    current_utc_time = datetime.now()
    formatted_time = current_utc_time.strftime("%Y-%m-%dT%H:%M:%SZ")

    query_params = {
        "AppId": AppId,
        "SignatureMethod": "HmacSHA1",
        "SignatureNonce": unique_id,
        "SignatureVersion": "V2.0",
        "Timestamp": formatted_time
    }

    params = f"AppId={AppId}&SignatureMethod=HmacSHA1&SignatureNonce={unique_id}&SignatureVersion=V2.0&Timestamp={formatted_time}"
    encoded_query = urlencode(query_params)
    sha256_hash = hashlib.sha256(encoded_query.encode()).hexdigest()
    print(sha256_hash)

    body = {
        'createTimestamp': '1750818036',
        'endFlag': '0',
        'messageId': 'endpoint_common_1455',
        'reasonContent': '嗯',
        'requestId': 'b5e6b3a37bdf4c0d88da664d754f32f0',
        'serviceName': 'deepseek_whole_quantify',
        'sessionId': '0cc048d920005d9ba1d55fb39cf50ca9'
    }
    print(body.get("endFlag", "1"))


def ds_test():

    unique_uuid = uuid.uuid4()
    name = "novel2script"
    request_url = f"http://{DEEPSEEK_HOST}/crab/api/aigc/task/bigmodel/deepseek?AppId={AppId}"
    headers = {"Content-Type": "application/json"}
    request_params = {
        "serviceName": "deepseek_whole",
        "serviceType": "text_to_text",
        "requestId": str(unique_uuid).replace('-', ''),
        "sessionId": str(uuid.uuid5(unique_uuid, name)).replace('-', ''),
    }
    model_params = {
        "useStream": False,
        "model": "DeepSeekR1",
        "maxTokens": "8192",
    }

    messages = [{"role": "user", "content": "什么是玄武湖"}]
    model_params["messages"] = messages
    request_params["params"] = model_params
    json_str = json.dumps(request_params)
    print(json_str)

    try:
        response = requests.post(
            request_url,
            data=json_str,  # 将字典转换为JSON字符串
            headers=headers)
        response.raise_for_status()
        print("请求成功！状态码:", response.status_code)
        print("响应内容:")
        response_content = response.content.decode('utf-8')
        print(response_content)

    except requests.exceptions.HTTPError as errh:
        print("HTTP错误:", errh)
    except requests.exceptions.ConnectionError as errc:
        print("连接错误:", errc)
    except requests.exceptions.Timeout as errt:
        print("超时错误:", errt)
    except requests.exceptions.RequestException as err:
        print("请求异常:", err)
    except ValueError:
        print("响应不是有效的JSON格式")
        print("原始响应:", response.text)


def ds_test_usestream(send_data):
    unique_uuid = uuid.uuid4()
    name = "novel2script"
    # 运行时拼 query，不再写死预生成的 Signature（需按服务端算法自行追加 Signature 参数）
    query = urlencode({
        "AppId": AppId,
        "SignatureMethod": "HmacSHA1",
        "SignatureNonce": str(unique_uuid).replace('-', ''),
        "SignatureVersion": "V1.0",
        "Timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    request_url = f"http://{DEEPSEEK_HOST}/crab/api/aigc/task/bigmodel/deepseek?{query}"
    headers = {"Content-Type": "application/json"}
    request_params = {
        # "serviceName": "deepseek_whole",
        "serviceName": "deepseek_V3",
        "serviceType": "text_to_text",
        "requestId": str(unique_uuid).replace('-', ''),
        "sessionId": str(uuid.uuid5(unique_uuid, name)).replace('-', ''),
    }
    model_params = {
        "useStream": True,
        "includeUsage": True,
        # "model": "DeepSeekR1",
        "model": "DeepSeekV3",
        "maxTokens": "8192",
    }

    messages = [{"role": "user", "content": send_data}]
    model_params["messages"] = messages
    request_params["params"] = model_params
    json_str = json.dumps(request_params)
    # print(json_str)

    try:
        response = requests.post(request_url,
                                 data=json_str,
                                 headers=headers,
                                 stream=True)
        start_time = time.time()
        if response.status_code != 200:
            print(f"请求失败，状态码: {response.status_code}")
            print(f"错误信息: {response.text}")
            return

        # print("开始接收流式响应...\n")

        full_response = []
        for line in response.iter_lines():
            if len(line) <= 0:
                continue
            decode_line = line.decode('utf-8')
            if decode_line and decode_line.startswith('data:'):
                chunk = decode_line[5:]  # 移除"data: "前缀

                try:
                    data = json.loads(chunk)
                    body = data.get("body", [])
                    endFlag = body.get("endFlag", "1")
                    reasonContent = body.get("reasonContent", "")
                    content = body.get("content", "")
                    if endFlag == "1":
                        # print("\n")
                        # print(chunk)
                        # print("response stream end。")
                        break
                    if len(reasonContent) > 0:
                        # print(reasonContent, end="", flush=True)
                        pass
                    if len(content) > 0:
                        # print(content, end="", flush=True)  # 实时打印
                        full_response.append(content)
                except json.JSONDecodeError:
                    print(f"\nJSON解析错误: {chunk}")

        # print(full_response)
        response.close()
        end_time = time.time()
        print("cost time = ", end_time - start_time)

    except requests.exceptions.HTTPError as errh:
        print("HTTP错误:", errh)
    except requests.exceptions.ConnectionError as errc:
        print("连接错误:", errc)
    except requests.exceptions.Timeout as errt:
        print("超时错误:", errt)
    except requests.exceptions.RequestException as err:
        print("请求异常:", err)
    except ValueError:
        print("响应不是有效的JSON格式")
        print("原始响应:", response.text)

    return full_response


if __name__ == "__main__":
    folder_path = os.environ.get("TEXT_DIR", "./text")
    output_file = './result.json'
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                result = json.load(f)
            print(f"已加载 {len(result)} 条现有结果，将继续处理剩余文件")
        except Exception as e:
            print(f"加载现有结果失败，将创建新文件: {str(e)}")
            result = []
    else:
        result = []
        print("结果文件不存在，将创建新文件")

    all_files = [f for f in os.listdir(folder_path) if f.endswith('_en.txt')]
    processed_files = {item.get('name') for item in result}
    files_to_process = [f for f in all_files if f not in processed_files]

    print(f"共有 {len(all_files)} 个待处理文件, 其中 {len(files_to_process)} 个待处理")

    for i, filename in enumerate(files_to_process, 1):
        current_result = {'name': filename}
        filepath = os.path.join(folder_path, filename)

        try:
            with open(filepath, 'r', encoding='utf-8') as file:
                user_prompt = file.read()
            print(f"({i}/{len(files_to_process)}) 读取文件 '{filename}' 成功")

            assistant_prompt = '\n输出这段描述的运镜、风格、内容所对应的原文内容，内容就用原始的文本和语言。输出格式为 JSON 对象，包含以下键：camera_movement, style, context。同一个键有多个输出时用 | 分隔'
            prompt = user_prompt + assistant_prompt

            full_response = ds_test_usestream(prompt)
            full_text = ''.join(full_response)

            # 清理JSON代码块
            cleaned_json = full_text.replace('```', '').strip()
            cleaned_json = cleaned_json.replace('json\n', '', 1).strip()
            # 修复末尾逗号
            cleaned_json = re.sub(r',\s*([\]}])', r'\1', cleaned_json)
            data = json.loads(cleaned_json)

            # 清理字段值中的\n和\
            def clean_value(value):
                if isinstance(value, str):
                    return value.replace('\n', ' ').replace('\\', '')
                return value

            cleaned_data = {k: clean_value(v) for k, v in data.items()}
            # 更新当前结果字典（合并name和解析出的字段）
            current_result.update(cleaned_data)  # 确保name字段不被覆盖

            print(
                f"处理成功: {json.dumps(current_result, ensure_ascii=False, indent=2)}"
            )

        except Exception as e:
            error_msg = f"处理文件 '{filename}' 时出错: {str(e)}"
            print(error_msg)
            current_result['error'] = error_msg  # 在字典中记录错误

        result.append(current_result)

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=4)
            print(f"✓ 已保存第 {len(result)} 条结果到 {output_file}\n")
        except Exception as e:
            print(f"保存结果失败: {str(e)}")

        time.sleep(1)
