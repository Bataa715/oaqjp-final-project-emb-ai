"""Emotion detection using the Watson NLP library."""
import json
import requests

EMOTIONS = ('anger', 'disgust', 'fear', 'joy', 'sadness')


def emotion_detector(text_to_analyse):
    """Return the five emotion scores and the dominant emotion for the text."""
    url = ('https://sn-watson-emotion.labs.skills.network/v1/'
           'watson.runtime.nlp.v1/NlpService/EmotionPredict')
    headers = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
    input_json = {"raw_document": {"text": text_to_analyse}}
    response = requests.post(url, json=input_json, headers=headers, timeout=10)

    if response.status_code == 400:
        result = {emotion: None for emotion in EMOTIONS}
        result['dominant_emotion'] = None
        return result

    emotions = json.loads(response.text)['emotionPredictions'][0]['emotion']
    emotions['dominant_emotion'] = max(EMOTIONS, key=lambda e: emotions[e])
    return emotions
