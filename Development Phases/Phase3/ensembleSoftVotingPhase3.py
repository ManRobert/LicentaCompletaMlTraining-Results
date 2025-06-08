import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input

model1 = load_model(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase2\custom_model_augumented.h5")
model2 = load_model(r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase1\resnet_model.h5")

input_shape = (128, 128, 3)
ensemble_input = Input(shape=input_shape)

output1 = model1(ensemble_input, training=False)
output2 = model2(ensemble_input, training=False)

avg_output = tf.keras.layers.Average()([output1, output2])

ensemble_model = Model(inputs=ensemble_input, outputs=avg_output)

ensemble_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

ensemble_model.save(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase3soft_voting_ensemble_model.h5")

# v2
# from tensorflow.keras.models import load_model, Model
# from tensorflow.keras.layers import Input, Lambda
#
# model1 = load_model(
#     r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase2\custom_model_augumented.h5")
# model2 = load_model(r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase1\resnet_model.h5")
#
# input_shape = (128, 128, 3)
# ensemble_input = Input(shape=input_shape)
#
# output1 = model1(ensemble_input, training=False)
# output2 = model2(ensemble_input, training=False)
#
# weighted_avg_output = Lambda(
#     lambda x: 0.3 * x[0] + 0.7 * x[1],
#     output_shape=(4,)
# )([output1, output2])
#
# ensemble_model = Model(inputs=ensemble_input, outputs=weighted_avg_output)
#
# ensemble_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
#
# ensemble_model.save(
#     r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase3\soft_voting_ensemble_modelv2.h5")
#
