## 1. Mistral-7B-Instruct-v0.3-Q8_0 (Best for instructions)

This is actually the strongest general model among the three for chat/instruction tasks.

Q8_0 is large but high quality.

Max context size: 8192 tokens

### Parameters

```
--ctx-size8192
--temp0.7
--top-p0.9
--repeat-penalty1.1
-ngl99
```

Mistral supports longer context better.

---

### To Run:

```json
llama-server \
-m /data/models/ttt/Mistral-7B-Instruct-v0.3-Q8_0.gguf \
--port 8081 \
--host 0.0.0.0 \
--ctx-size 8192 \
--temp 0.7 \
--top-p 0.9 \
--repeat-penalty 1.1 \
-ngl 99
```

---

### Access

```
curl http://10.10.0.218:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Mistral-7B-Instruct-v0.3-Q8_0.gguf",
    "messages": [
      {"role": "user", "content": "What is a VLAN, explain deeply."}
    ],
    "max_tokens": 500
  }'
 
```

---

---

Response:

```json
{
  "choices": [
    {
      "finish_reason": "length",
      "index": 0,
      "message": {
        "role": "assistant",
        "content": " A Virtual Local Area Network (VLAN) is a logical sub-network that is created on a physical LAN by segmenting the network into separate broadcast domains. Each VLAN acts as if it were a separate LAN, even though it may physically reside on the same LAN as other VLANs.\n\nHere are some key points about VLANs:\n\n1. **Broadcast Domain**: A VLAN is a group of devices connected together in a network and sharing the same broadcast domain. In a standard Ethernet network, all devices on the same physical LAN form a single broadcast domain. By creating multiple VLANs, you can limit the scope of broadcast traffic within your network, reducing bandwidth consumption and improving performance.\n\n2. **Security**: VLANs can also improve network security by separating devices into logical groups based on their function or location. For example, you might create a VLAN for all devices in your HR department, a separate VLAN for all servers, and another VLAN for all devices in your accounting department. By doing so, traffic between these different groups is restricted, making it more difficult for unauthorized users to gain access to sensitive information.\n\n3. **Flexibility**: VLANs provide greater flexibility in network design by allowing you to group devices together in a logical manner rather than being limited by their physical location on the network. This makes it easier to move devices between locations without having to reconfigure the entire network.\n\n4. **Tagging**: To identify which frame belongs to which VLAN, each frame is tagged with a VLAN identifier (VID). This tagging process can be performed using one of two methods: IEEE 802.1Q or ISL (Inter-Switch Link). The most commonly used method is IEEE 802.1Q.\n\n5. **Management**: VLANs are typically managed by a network administrator who defines the VLAN structure, assigns devices to specific VLANs, and configures switches to enforce the VLAN structure. Some newer networks use auto-VLAN configuration features that allow devices to automatically join or leave VLANs based on their IP address or other characteristics.\n\n6. **Types of VLANs**: There are several types of VLANs, including:\n   - **Static VLANs**: These are manually configured VLANs where"
      }
    }
  ],
  "created": 1772178645,
  "model": "Mistral-7B-Instruct-v0.3-Q8_0.gguf",
  "system_fingerprint": "b8164-b68d75165",
  "object": "chat.completion",
  "usage": {
    "completion_tokens": 500,
    "prompt_tokens": 14,
    "total_tokens": 514
  },
  "id": "chatcmpl-xrCjraOgStJrzwfWR64vZqrObJrn0vnC",
  "timings": {
    "cache_n": 0,
    "prompt_n": 14,
    "prompt_ms": 78.858,
    "prompt_per_token_ms": 5.632714285714286,
    "prompt_per_second": 177.53430216338228,
    "predicted_n": 500,
    "predicted_ms": 12382.014,
    "predicted_per_token_ms": 24.764028,
    "predicted_per_second": 40.38115285607011
  }
}
```

## Speech To Text:

## 2. Whisper:

Max context: 30 seconds of audio

To Run:

```json
whisper-server \
  -m /data/models/stt/ggml-large-v3.bin \
  --host 0.0.0.0 \
  --port 8082
```

### To Access:

```json
curl [http://10.10.0.218:8082/inference](http://10.10.0.218:8080/inference) \
-H "Content-Type: multipart/form-data" \
-F file="@harvard.wav" \
-F model="whisper-1"
```

Response:

```json

{"text":" The stale smell of old beer lingers.\n It takes heat to bring out the odor.\n A cold dip restores health and zest.\n A salt pickle tastes fine with ham.\n Tacos al pastor are my favorite.\n A zestful food is the hot cross bun.\n"}%
```

Almost instant: 

system_info: n_threads = 4 / 8 | WHISPER : COREML = 0 | OPENVINO = 0 | CUDA : ARCHS = 750,800,860,890,1200,1210 | PEER_MAX_BATCH_SIZE = 128 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | OPENMP = 1 | REPACK = 1 |

operator(): processing 'harvard.wav' (293699 samples, 18.4 sec), 4 threads, 1 processors, lang = en, task = transcribe, timestamps = 1 ...

## Text-To-Speech

### 3. Qwen3TTS

max context size: 8000 tokens

To Run:

```bash
/data/models/tts/env_tts_qwen/bin/python /data/models/tts/qwen_api.py
```

To Access:

```json
curl -X POST "http://10.10.0.218:8083/tts/non-streaming" \
  -F "text=How does a beer taste. I should ask someone who drink them regularly" \
  -F "language=English" \
  -F "ref_text=The stale smell of old beer lingers. It takes heat to bring out the odor. A cold dip restores health and zest. A salt pickle tastes fine with ham. Tacos al pastor are my favorite. A zestful food is the hot cross bun." \
  -F "ref_audio=@harvard.wav" \
  --output harvard-generated.wav
```

Responses:

https://drive.google.com/drive/folders/1KbPSPjZ7a-5YnyNzfP9b6aEuLTCpydKY?usp=drive_link

![image.png](attachment:59d50987-5c67-4417-a722-9cad0c2869f4:image.png)