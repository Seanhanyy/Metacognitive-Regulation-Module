import sys
import matplotlib.pyplot as plt
import numpy as np

np.set_printoptions(suppress=True)
from sklearn import datasets, linear_model

from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import cross_val_score

from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten
from keras.utils import np_utils
import pandas as pd
from keras.models import Model

from sklearn.svm import SVC

from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier

from sklearn.metrics import roc_curve, auc

import pywt

scorelist = []

import keras

from tensorflow.keras.optimizers import SGD
from keras.models import load_model
from keras.layers import Dropout
from keras.layers import Embedding
from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.layers import Input
import numpy as np
import math
from keras.layers import concatenate

# In[595]:


from scipy.io import loadmat

import scipy.io as scio

from scipy.io import loadmat

import scipy.io as scio
import scipy.io as scio
from sklearn import preprocessing

data_path1 = "./eeg_data.mat"  # 原始数据

data1 = scio.loadmat(data_path1)

x = data1['DATA']
x = x.swapaxes(1, 2)
print(x.shape)

X1 = []
F7 = x[:,:,3:4]
F4 = x[:,:,5:6]
FC1= x[:,:,8:9]
#C3 = x[:,:,12:13]
P3 = x[:,:,21:22]
Pz = x[:,:,22:23]
P4 = x[:,:,23:24]
#X = X + [F7, F4, P3, Pz, P4]
X1 = X1 + [F4, FC1, P3, Pz, P4]
X1 = np.array(X1)
X1 = np.squeeze(X1, axis=3)
X1 = X1.swapaxes(0, 2)
X1 = X1.swapaxes(0, 1)

print(X1.shape)
all_data1 = np.zeros((8298, 231, 5))
for i in range(5):
    train_data1 = X1[:, :, i:i + 1]
    newdata1 = np.squeeze(train_data1, axis=2)
    newdata1 = preprocessing.MaxAbsScaler().fit_transform(newdata1)
    newdata1 = np.expand_dims(newdata1, axis=2)
    newdata1 = np.array(newdata1)
    all_data1[:, :, i:i + 1] = newdata1
X1 = all_data1
data_path21 = "./231-5通道/cwgan231-3r-5-1.mat"  # 生成数据
data_path22 = "./231-5通道/cwgan231-3r-5-2.mat"  # 生成数据

data21 = scio.loadmat(data_path21)
data22 = scio.loadmat(data_path22)

X21 = data21['eeg']
X22 = data22['eeg']

X2 = np.row_stack((X21, X22))
# X2=[X21,X22,X23]
X2 = np.array(X2)
print(X2.shape)
all_data2 = np.zeros((30720, 231, 5))
X2 = np.array(X2)

for i in range(5):
    train_data2 = X2[:, :, i:i + 1]

    newdata2 = np.squeeze(train_data2, axis=2)
    newdata2 = preprocessing.MaxAbsScaler().fit_transform(newdata2)
    newdata2 = np.expand_dims(newdata2, axis=2)
    newdata2 = np.array(newdata2)
    all_data2[:, :, i:i + 1] = newdata2

X2 = all_data2

a1 = X1[0:2820, :, :]
a2 = X2[0:5640, :, :]
b1 = X1[2820:5766, :, :]
b2 = X2[15360:21252, :, :]

data = np.concatenate((a1, a2, b1, b2))

X = data.reshape(17298, 21, 11, 5)  # 3411, 4026, 3888
data = pd.read_csv("./231lable-2.csv")
Y = data.iloc[:, 1].values
Y = np_utils.to_categorical(Y, num_classes=2)


def random_shuffle(X, Y):
    randnum = np.random.randint(0, 1234)
    np.random.seed(randnum)
    np.random.shuffle(X)
    np.random.seed(randnum)
    np.random.shuffle(Y)
    return X, Y


X, Y = random_shuffle(X, Y)
'''

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2);
print(x_train.shape)
'''


class LossHistory(keras.callbacks.Callback):
    def on_train_begin(self, logs={}):
        self.losses = {'batch': [], 'epoch': []}
        self.accuracy = {'batch': [], 'epoch': []}
        self.val_loss = {'batch': [], 'epoch': []}
        self.val_acc = {'batch': [], 'epoch': []}

    def on_batch_end(self, batch, logs={}):
        self.losses['batch'].append(logs.get('loss'))
        self.accuracy['batch'].append(logs.get('acc'))
        self.val_loss['batch'].append(logs.get('val_loss'))
        self.val_acc['batch'].append(logs.get('val_acc'))

    def on_epoch_end(self, batch, logs={}):
        self.losses['epoch'].append(logs.get('loss'))
        self.accuracy['epoch'].append(logs.get('acc'))
        self.val_loss['epoch'].append(logs.get('val_loss'))
        self.val_acc['epoch'].append(logs.get('val_acc'))

    def loss_plot(self, loss_type):
        iters = range(len(self.losses[loss_type]))
        plt.figure()
        # acc
        plt.plot(iters, self.accuracy[loss_type], 'r', label='train acc')
        # loss
        plt.plot(iters, self.losses[loss_type], 'g', label='train loss')
        if loss_type == 'epoch':
            # val_acc
            plt.plot(iters, self.val_acc[loss_type], 'b', label='val acc')
            # val_loss
            plt.plot(iters, self.val_loss[loss_type], 'k', label='val loss')
        plt.grid(True)
        plt.xlabel(loss_type)
        plt.ylabel('acc-loss')
        plt.legend(loc="upper right")
        plt.show()


from keras.models import Model
from keras.layers.core import Dense, Activation, Permute, Dropout
from keras.layers.convolutional import Conv2D, MaxPooling2D, AveragePooling2D
from keras.layers.convolutional import SeparableConv2D
# from keras.layers.normalization import BatchNormalization
from keras.layers.normalization import BatchNormalization
from keras.layers import SpatialDropout2D
from keras.constraints import max_norm

from keras.layers.advanced_activations import ELU
from keras.regularizers import l1_l2
from keras.layers import Input, Flatten


def EEGNet():
    '''
    input_conv = Input((500, 300, 1), name='input')
    # The EEG data (X_train, X_test needs to be in the format: (eeg_epochs)x(channels)x(time_steps)
    conv_block1 = Conv2D(16, (300, 1), input_shape=(500, 300, 1),
                         kernel_regularizer=l1_l2(l1=0.0001, l2=0.0001),
                         name='conv_layer1')(input_conv)
    conv_block1 = BatchNormalization(axis=-1, name='bn_1')(conv_block1)
    conv_block1 = ELU(name='elu_1')(conv_block1)
    conv_block1 = Dropout(0.25, name='dropout_1')(conv_block1)
    '''
    ###
    input_conv = Input((21, 11, 5), name='input')
    # The EEG data (X_train, X_test needs to be in the format: (eeg_epochs)x(channels)x(time_steps)
    conv_block1 = Conv2D(16, (11, 1), input_shape=(21, 11, 5),
                         kernel_regularizer=l1_l2(l1=0.0001, l2=0.0001),
                         name='conv_layer1')(input_conv)
    conv_block1 = BatchNormalization(axis=-1, name='bn_1')(conv_block1)
    conv_block1 = ELU(name='elu_1')(conv_block1)
    conv_block1 = Dropout(0.25, name='dropout_1')(conv_block1)
    ###

    # permute_block changes dimension ordering to (time_steps)x(Channels)X(1)

    permute_block = Permute((2, 1, 3), name='permute_1')(conv_block1)
    conv_block2 = Conv2D(4, (2, 16), padding='same',
                         kernel_regularizer=l1_l2(l1=0.0, l2=0.0001),
                         strides=(2, 4), name='conv_layer2')(permute_block)

    conv_block2 = BatchNormalization(axis=-1, name='bn_2')(conv_block2)
    conv_block2 = ELU(name='elu_2')(conv_block2)
    conv_block2 = Dropout(0.25, name='dropout_2')(conv_block2)
    conv_block3 = Conv2D(4, (8, 2), padding='same',
                         kernel_regularizer=l1_l2(l1=0.0, l2=0.0001),
                         strides=(2, 4), name='conv_layer3')(conv_block2)
    conv_block3 = BatchNormalization(axis=-1, name='bn_3')(conv_block3)
    conv_block3 = ELU(name='elu_3')(conv_block3)
    conv_block3 = Dropout(0.25, name='dropout_3')(conv_block3)

    flatten_layer = Flatten(name='flatten')(conv_block3)
    dense_layer = Dense(2, name='dense')(flatten_layer)  # 4
    out_put = Activation('softmax', name='softmax')(dense_layer)
    model = Model(inputs=input_conv, outputs=out_put)

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    return model


nbatch_size = 512
nEpoches = 30


def runTrain(model, x_train, x_test, y_train, y_test):
    history = LossHistory()
    model.fit(x_train, y_train, batch_size=nbatch_size, epochs=nEpoches, validation_data=(x_test, y_test),
              callbacks=[history], shuffle=True)
    history.loss_plot('epoch')
    score = model.evaluate(x_test, y_test, batch_size=nbatch_size)
    print('evaluate score:', score)
    pass


def test():
    # print(x_train.shape)
    model = EEGNet()
    # print(model.get_weights()[0])
    # runTrain(model, x_train, x_test, y_train, y_test)xiugai
    return model


from sklearn.model_selection import train_test_split

seed = 42
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=seed)
import time
# ----------------------------TRAIN_修改--------------------------------
# ----------------------------TRAIN_修改--------------------------------
# ----------------------------TRAIN_修改--------------------------------
# ----------------------------TRAIN_修改--------------------------------
import keras.backend as K
import scipy.io as sio
from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=True)

from sklearn.metrics import f1_score
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import accuracy_score, roc_curve, auc, precision_score, recall_score, roc_auc_score

i = 0
Loss = []
Acc = []
Val_Acc = []
Val_loss = []
sum = 0
acc = []
sco = []
roc = []
pre = []
rec = []

import joblib

acc_temp = 0
from sklearn.preprocessing import label_binarize

TRAIN_START = time.time()
for train_index, test_index in kf.split(x_train):
    K.clear_session()
    i += 1
    x_train_, y_train_ = x_train[train_index], y_train[train_index]
    x_test_, y_test_ = x_train[test_index], y_train[test_index]
    model = test()
    print(x_train_.shape)
    print(y_train_.shape)
    # history = model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=nEpoches,batch_size=nbatch_size, callbacks=[early_stopping])
    history = model.fit(x_train_, y_train_, validation_data=(x_test_, y_test_), epochs=nEpoches, batch_size=nbatch_size)
    pred = model.predict(x_test_)
    y_pred_ = model.predict([x_test_])
    y_pred_ = np.argmax(y_pred_, axis=1)
    y_true_ = np.argmax(y_test_, axis=1)
    # 添加

    print("KFold第%d组：" % (i))
    Loss.append(history.history['loss'])
    Val_loss.append(history.history['val_loss'])
    Acc.append(history.history['accuracy'])
    Val_Acc.append(history.history['val_accuracy'])

    print("Accuracy:")
    accuray = accuracy_score(y_true_, y_pred_)
    print(accuray)
    acc.append(accuray)
    if accuray >= acc_temp:
        joblib.dump(model, './test.pkl')
        acc_temp = accuray
        print('---------------------', '已保存模型：', i, '---------------------')
    print("Precision:")
    prec = precision_score(y_true_, y_pred_, average=None)
    print(prec)
    pre.append(prec)

    print("F1 Score:")
    f1_sc = f1_score(y_true_, y_pred_, average=None)
    print(f1_sc)
    sco.append(f1_sc)

    print("Recall Score:")
    recall = recall_score(y_true_, y_pred_, average=None)
    print(recall)
    rec.append(recall)

    n_class = 2
    y_one_hot_ = label_binarize(y=y_test_, classes=np.arange(n_class))
    y_score_pro_ = model.predict(x_test_)

    auc_ = roc_auc_score(y_one_hot_, y_score_pro_, average='micro')
    print("ROC-AUC:")
    print(auc_)
    roc.append(auc_)
print("VAL_Accuracy:")
print(np.mean(acc), np.std(acc))
print("VAL_Precision::")
print(np.mean(pre), np.std(pre))
print("VAL_Recall Score:")
print(np.mean(rec), np.std(rec))
print("VAL_F1 Score:")
print(np.mean(sco), np.std(sco))
print("VAL_ROC-AUC:")
print(np.mean(roc), np.std(roc))
sio.savemat('./VAL_accloss.mat', {'loss': Loss, 'val_loss': Val_loss, 'acc': Acc, 'val_acc': Val_Acc})
# ----------------------------TRAIN_修改--------------------------------
# ----------------------------TRAIN_修改--------------------------------
# ----------------------------TRAIN_修改--------------------------------
# ----------------------------TRAIN_修改--------------------------------

# ----------------------------TEST_修改--------------------------------
# ----------------------------TEST_修改--------------------------------
# ----------------------------TEST_修改--------------------------------
# ----------------------------TEST_修改--------------------------------

print('----------------------------------------------------------------------------------')
model = joblib.load('./test.pkl')

history = model.fit(x_train, y_train, epochs=nEpoches, batch_size=nbatch_size)
TRAIN_END = time.time()
# pred = model.predict(X_test)
y_pred = model.predict([x_test])
y_pred = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

print("TEST_Accuracy:")
print(accuracy_score(y_true, y_pred))
print("TEST_Precision::")
TEST_Precision=precision_score(y_true, y_pred, average=None)
#print(precision_score(y_true, y_pred, average=None))
print(np.mean(TEST_Precision))
print("TEST_Recall Score:")
TEST_Recall=recall_score(y_true, y_pred, average=None)
print(np.mean(TEST_Recall))
print("TEST_F1 Score:")
TEST_F1=f1_score(y_true, y_pred, average=None)
#print(f1_score(y_true, y_pred, average=None))
print(np.mean(TEST_F1))
n_class = 2
y_one_hot = label_binarize(y=y_test, classes=np.arange(n_class))
y_score_pro = model.predict(x_test)

auc = roc_auc_score(y_one_hot, y_score_pro, average='micro')
print("TEST_ROC-AUC:")
print(auc)

print('训练时间为：', (TRAIN_END - TRAIN_START))

# ----------------------------TEST_修改--------------------------------
# ----------------------------TEST_修改--------------------------------
# ----------------------------TEST_修改--------------------------------
# ----------------------------TEST_修改--------------------------------
