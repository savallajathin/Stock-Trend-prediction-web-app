
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pandas_datareader as data
import yfinance as yf
from keras.models import load_model
import streamlit as st


start='2010-01-01'
end='2019-12-31'

st.title('Stock Trend Prediction')
user_input=st.text_input('Enter Stock Ticker','AAPL')


df=yf.download(user_input,start=start,end=end)
#descibing data
st.subheader('data from 2010-2019')
st.write(df.describe())
#visualization
st.subheader('ClosingPrice vs TimeChart')
fig=plt.figure(figsize=(12,6))
plt.plot(df.Close)
st.pyplot(fig)

st.subheader('ClosingPrice vs TimeChart WITH 100MA')
m100=df.Close.rolling(100).mean()
fig=plt.figure(figsize=(12,6))
plt.plot(m100)
plt.plot(df.Close)
st.pyplot(fig)


st.subheader('ClosingPrice vs TimeChart WITH 100MA AND 200MA')
m100=df.Close.rolling(100).mean()
m200=df.Close.rolling(200).mean()

fig=plt.figure(figsize=(12,6))
plt.plot(m100)
plt.plot(m200)
plt.plot(df.Close)
st.pyplot(fig)





#Split into Training and Testing
data_train=pd.DataFrame(df['Close'][0:int(len(df)*0.70)])
data_test=pd.DataFrame(df['Close'][int(len(df)*0.70):int(len(df))])

from sklearn.preprocessing import MinMaxScaler
scaler=MinMaxScaler(feature_range=(0,1))
data_train_array=scaler.fit_transform(data_train)


#LOAD MODEL
model=load_model('keras_model.h5')



#testing part

past_100_days=data_train.tail(100)
final_df = pd.concat([past_100_days, data_test], ignore_index=True)
input_data=scaler.fit_transform(final_df)

x_test=[]
y_test=[]


for i in range(100,input_data.shape[0]):
    x_test.append(input_data[i-100:i])
    y_test.append(input_data[i,0])
x_test,y_test=np.array(x_test),np.array(y_test)
y_predicted=model.predict(x_test)
scalar=scaler.scale_

scalefactor=1/scalar[0]
y_predicted=y_predicted*scalefactor
y_test=y_test*scalefactor

#final grapg
st.subheader('Predictions vs Original')
fig2=plt.figure(figsize=(12,6))
plt.plot(y_test,'b',label='orginalprice')
plt.plot(y_predicted, 'r',label='predictedprice')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
st.pyplot(fig2)


