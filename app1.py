import io
import numpy as np
from flask import Flask, request, render_template
from keras.preprocessing import image
from keras.models import model_from_json

app = Flask(__name__)

# Load the model
json_file = open('model1.json', 'r')
loaded_model_json = json_file.read()
json_file.close()
model = model_from_json(loaded_model_json)
model.load_weights("model1.h5")

@app.route('/', methods=["GET", "POST"])
def index():
    return render_template('index.html')

@app.route('/predict.html', methods=["POST"])
def predict():
    if request.method == 'POST':
        # Check if file was uploaded
        if 'a' not in request.files or request.files['a'].filename == '':
            return render_template('predict.html', output="No file uploaded")

        label = ["cellulitis", "impetigo", "athlete_foot", "nail_fungus", "ringworm",
                 "cutaneous", "chickenpox", "shingles"]
        
        img = request.files['a']  # Get uploaded image
        test_image = image.load_img(io.BytesIO(img.read()), target_size=(128, 128))  # FIXED

        test_image = image.img_to_array(test_image)
        test_image = np.expand_dims(test_image, axis=0)

        result = model.predict(test_image)
        label2 = label[np.argmax(result)]  # Get the predicted label
        output = label2

        return render_template('predict.html', output=output)

if __name__ == '__main__':
    app.run(debug=True)
