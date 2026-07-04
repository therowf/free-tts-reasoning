import os
import re
import io
import asyncio
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from huggingface_hub import AsyncInferenceClient
from kokoro import KPipeline

app = FastAPI()

client = AsyncInferenceClient(api_key=os.getenv("HF_KEY"), provider="auto")

# Initialize Kokoro Pipeline for American English ('a')
pipeline = KPipeline(lang_code='a')

def generate_audio_chunks(text):
    """Synchronous function to generate audio inside a background thread."""
    return list(pipeline(text, voice='af_heart', speed=1.0))

@app.get("/chat")
async def chat_endpoint(q: str) -> StreamingResponse:
    prompt = q.strip()
    prompt = prompt.replace("\n", " ").strip()
    prompt = re.sub(r'\s+', ' ', prompt)
    prompt = prompt[:100]  # Limit to 100 characters
    
    if not prompt:
        raise HTTPException(status_code=400, detail="Missing 'prompt'.")

    async def generate():
        try:
            response_stream = await client.chat.completions.create(
                model="openai/gpt-oss-20b:fastest",
                max_tokens=200,
                stream=True,
                messages=[{
                    "role": "system",
                    "content": """
                    You are a helpful assistant that provides information and answers questions.
                    Make sure to respond in a clear and concise manner max of 2 sentences. Do not provide any additional commentary or explanations.
                    """
                }, {
                    "role": "user",
                    "content": prompt
                }],
            )
            
            buffer = ""
            # Matches complete sentences instantly so we can pass them to TTS without waiting for trailing spaces
            sentence_end_pattern = re.compile(r'[^.!?]+[.!?]')

            async for chunk in response_stream:
                token = chunk.choices[0].delta.content
                if token:
                    buffer += token
                    
                    # Check if we have complete sentences ready for TTS
                    matches = list(sentence_end_pattern.finditer(buffer))
                    if matches:
                        last_match = matches[-1]
                        end_index = last_match.end()
                        
                        sentence_to_speak = buffer[:end_index].strip()
                        buffer = buffer[end_index:]
                        
                        # Generate TTS in a background thread to prevent blocking FastAPI's event loop
                        audio_results = await asyncio.to_thread(generate_audio_chunks, sentence_to_speak)
                        
                        for _, _, audio_array in audio_results:
                            if audio_array is not None:
                                # Write raw numpy array into binary WAV bytes
                                raw_buffer = io.BytesIO()
                                sf.write(raw_buffer, audio_array, 24000, format='WAV')
                                yield raw_buffer.getvalue() # Yield the raw binary chunk directly
            
            # Process any remaining text in the buffer after the LLM finishes
            if buffer.strip():
                audio_results = await asyncio.to_thread(generate_audio_chunks, buffer.strip())
                for _, _, audio_array in audio_results:
                    if audio_array is not None:
                        raw_buffer = io.BytesIO()
                        sf.write(raw_buffer, audio_array, 24000, format='WAV')
                        yield raw_buffer.getvalue()

        except Exception as e:
            print(f"Streaming Exception: {str(e)}")

    # Returning audio/wav triggers the browser's native HTML5 audio controls player cleanly
    return StreamingResponse(generate(), media_type="audio/wav")