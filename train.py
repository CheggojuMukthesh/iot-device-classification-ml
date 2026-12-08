"""Compare baseline classifiers with a denoising autoencoder + decision tree."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, ConfusionMatrixDisplay
ROOT=Path(__file__).resolve().parent
TARGET='device_category'
CAT=['protocol_type','service','flag']

def encode(model, x):
    # First three hidden layers lead to the compressed bottleneck.
    for w,b in zip(model.coefs_[:3],model.intercepts_[:3]):
        x=np.maximum(x @ w + b,0)
    return x

def main():
    out=ROOT/'outputs'
    out.mkdir(exist_ok=True)
    df=pd.read_csv(ROOT/'data/synthetic_iot.csv').drop_duplicates().dropna(subset=[TARGET])
    x=df.drop(columns=TARGET)
    y=df[TARGET]
    xtr,xte,ytr,yte=train_test_split(x,y,test_size=.2,random_state=42,stratify=y)
    num=[c for c in x.columns if c not in CAT]
    pre=ColumnTransformer([
        ('num',make_pipeline(SimpleImputer(strategy='median'),MinMaxScaler(clip=True)),num),
        ('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),CAT)])
    a=pre.fit_transform(xtr)
    b=pre.transform(xte)
    rng=np.random.default_rng(42)
    ae=MLPRegressor(hidden_layer_sizes=(32,16,6,16,32),activation='relu',max_iter=800,
                   random_state=42,early_stopping=True,tol=1e-5)
    # Reconstruct clean features from noisy input, training only on the training split.
    ae.fit(a+rng.normal(0,.08,a.shape),a)
    unseen=pd.read_csv(ROOT/'data/synthetic_test.csv')
    u=pre.transform(unseen)
    models=[('Gaussian NB',GaussianNB(),a,b,u),('Multinomial NB',MultinomialNB(),a,b,u),
            ('Decision Tree',DecisionTreeClassifier(random_state=42,max_depth=8),a,b,u),
            ('DAE-Tree',DecisionTreeClassifier(random_state=42,max_depth=8),encode(ae,a),encode(ae,b),encode(ae,u))]
    rows=[]
    for name,model,tr,te,new in models:
        model.fit(tr,ytr)
        pred=model.predict(te)
        p,r,f,_=precision_recall_fscore_support(yte,pred,average='weighted',zero_division=0)
        rows.append(dict(model=name,accuracy=accuracy_score(yte,pred),precision=p,recall=r,f1=f))
        ConfusionMatrixDisplay.from_predictions(yte,pred,xticks_rotation=30)
        plt.title(name+' (synthetic data)')
        plt.tight_layout()
        plt.savefig(out/(name.lower().replace(' ','_')+'.png'))
        plt.close()
        unseen[name]=model.predict(new)
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/'metrics.csv',index=False)
    unseen.to_csv(out/'predictions.csv',index=False)
    y.value_counts().plot.bar(title='Synthetic device distribution')
    plt.tight_layout(); plt.savefig(out/'device_distribution.png'); plt.close()
    print(metrics.to_string(index=False))
if __name__=='__main__':
    main()
