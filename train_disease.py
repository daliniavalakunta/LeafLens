import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ==========================
# DATASET PATH
# ==========================

dataset_path = "plant_disease_dataset"

# ==========================
# IMAGE GENERATOR
# ==========================

train_datagen = ImageDataGenerator(

    rescale=1./255,

    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(

    dataset_path,

    target_size=(128, 128),

    batch_size=32,

    class_mode='categorical',

    subset='training'
)

val_data = train_datagen.flow_from_directory(

    dataset_path,

    target_size=(128, 128),

    batch_size=32,

    class_mode='categorical',

    subset='validation'
)

# ==========================
# CNN MODEL
# ==========================

model = Sequential()

model.add(

    Conv2D(

        32,

        (3,3),

        activation='relu',

        input_shape=(128,128,3)
    )
)

model.add(MaxPooling2D(pool_size=(2,2)))

model.add(

    Conv2D(

        64,

        (3,3),

        activation='relu'
    )
)

model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Flatten())

model.add(Dense(128, activation='relu'))

model.add(

    Dense(

        train_data.num_classes,

        activation='softmax'
    )
)

# ==========================
# COMPILE MODEL
# ==========================

model.compile(

    optimizer='adam',

    loss='categorical_crossentropy',

    metrics=['accuracy']
)

# ==========================
# TRAIN MODEL
# ==========================

model.fit(

    train_data,

    validation_data=val_data,

    epochs=5
)

# ==========================
# SAVE MODEL
# ==========================

model.save("disease_model.h5")

print("✅ disease_model.h5 CREATED SUCCESSFULLY")