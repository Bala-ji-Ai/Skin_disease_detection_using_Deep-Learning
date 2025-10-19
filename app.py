import io
from keras.preprocessing import image
from keras._tf_keras.keras.preprocessing.image import ImageDataGenerator
from keras.models import model_from_json
import numpy as np
from flask import Flask,request,render_template

app=Flask(__name__)
json_file = open('model1.json', 'r')
loaded_model_json = json_file.read()
json_file.close()
model = model_from_json(loaded_model_json)
model.load_weights("model1.h5")


@app.route('/',methods=["GET","POST","FILES"])
def index():
    if request.method=='POST':
        img=request.files['a']
    return render_template('index.html')
@app.route('/predict.html',methods=["GET","POST","FILES"])
def predict():
    if request.method=='POST':
        output=""
        label = ["cellulitis","impetigo","athlete_foot","nail_fungus","ringworm","cutaneous","chickenpox","shingles"]
        img=request.files['a']
        test_image = image.load_img(io.BytesIO(img.read()), target_size = (128, 128))
        test_image = image.img_to_array(test_image)
        test_image = np.expand_dims(test_image, axis = 0)
        result = model.predict(test_image)
        fresult=np.max(result)
        label2=label[result.argmax()]
        output=label2
    
    return render_template('predict.html',output=output)
if __name__=='__main__':
    app.run(debug=True)
