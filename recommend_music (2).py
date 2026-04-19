import cv2
import time
import webbrowser
from deepface import DeepFace
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from mood_to_genre import emotion_to_genre

# ------------------- Spotify Setup -------------------
CLIENT_ID = "da0087996ed24bbfbea373b887a66fbb"
CLIENT_SECRET = "d75750745be0437d9ae575d0e1aedb06"
REDIRECT_URI = "http://127.0.0.1:3000/callback"  # loopback IP allowed
SCOPE = "playlist-modify-private"

sp = spotipy.Spotify(auth_manager=SpotifyOAuth(client_id=CLIENT_ID,
                                               client_secret=CLIENT_SECRET,
                                               redirect_uri=REDIRECT_URI,
                                               scope=SCOPE))
USERNAME = sp.me()['id']

playlist_id = None
playlist_opened = False
last_genre = None
last_mood_time = 0
MIN_INTERVAL = 30  # seconds cooldown between playlist updates

# ------------------- Emojis -------------------
EMOJI_MAP = {
    "angry": "😡",
    "sad": "😢",
    "happy": "😄",
    "surprise": "😲",
    "fear": "😱",
    "neutral": "🙂",
    "disgust": "🤢"
}

# ------------------- Emotion Detection -------------------
def get_emotion(frame):
    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        return result[0]['dominant_emotion'].lower()
    except:
        return "neutral"

# ------------------- Playlist Handling -------------------
def create_or_update_playlist(genres):
    global playlist_id, playlist_opened
    genre = genres[0]

    # Search top 5 tracks using controlled genre keyword
    results = sp.search(q=genre, type="track", limit=5)
    track_items = results['tracks']['items']

    if not track_items:
        print(f"⚠️ No tracks found for '{genre}'. Skipping playlist update.")
        return

    track_uris = [track['uri'] for track in track_items]

    if playlist_id is None:
        # Create playlist first time
        playlist_name = genre
        playlist = sp.user_playlist_create(USERNAME, playlist_name, public=False)
        playlist_id = playlist['id']
        if not playlist_opened:
            playlist_url = sp.playlist(playlist_id)['external_urls']['spotify']
            webbrowser.open(playlist_url)
            playlist_opened = True
    else:
        # Replace old tracks with new ones
        sp.playlist_replace_items(playlist_id, [])
    
    sp.playlist_add_items(playlist_id, track_uris)

    # Terminal output
    print(f"{EMOJI_MAP.get(genre.replace('moodmusic_', ''), '')} Emotion detected: {genre.replace('moodmusic_', '').capitalize()}")
    print("Top tracks:")
    for i, track in enumerate(track_items, start=1):
        print(f"{i}. {track['name']} - {track['artists'][0]['name']}")
    print("------------------------------------------------")

# ------------------- Main Loop -------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    
    emotion = get_emotion(frame)
    genres = emotion_to_genre(emotion)

    current_time = time.time()
    time_since_last_mood = current_time - last_mood_time

    # Only trigger playlist for non-neutral moods
    if genres[0] != "moodmusic_neutral":
        if genres[0] != last_genre or time_since_last_mood > MIN_INTERVAL:
            create_or_update_playlist(genres)
            last_mood_time = current_time
            last_genre = genres[0]

    # Display emoji + emotion on webcam
    emoji = EMOJI_MAP.get(emotion, "")
    cv2.putText(frame, f"{emoji} {emotion.capitalize()}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Mood Music Recommender", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
