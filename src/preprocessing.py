"""
preprocessing utilities
- import precleaned data
- Impute Null values
- scale data
- Encode categorical data
- Train - Test split
"""

#Imports
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from typing import List,Tuple
from src.config import DATA_DIR,CLEANED_DATA_PATH,TARGET_COL,TEST_SIZE,RANDOM_STATE

#Load pre-cleaned data
def load_data(data_path:Path=CLEANED_DATA_PATH):
    """
    this is pre-coleaned data
    Remove leading whitespaces from column
    return cleaned columns
    """

    df=pd.read_csv(data_path)
    #Normalise 
    df.columns=[str(c).strip() for c in df.columns.to_list()]
    return df

#Extract categorical and Numeric ciolumns
def _extract_cat_cols_num_cols(df:pd.DataFrame):
    cat_cols=df.select_dtypes(include = ["object", "category","bool"]).columns.to_list()
    num_cols=df.select_dtypes(include = ["int64", "float64","number"]).columns.to_list()
    return cat_cols,num_cols

#Build preprocessor
def build_preprocessor(df_or_X:pd.DataFrame): # can be dataframe or can be feature frame
    #Create a back up
    df=df_or_X.copy()
    # If target column is present, drop the column
    if TARGET_COL in df.columns:
        df = df.drop(columns = TARGET_COL)
    else:
        df = df
    
    # Extract numeric ans categorical columns
    cat_cols,num_cols = _extract_cat_cols_num_cols(df)

    #Numeric pipeline
    num_transformer=Pipeline(steps = [
        ("imputer",SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())
    ])

    #Categorical pipeline: Impute->OneHotEncoding
    cat_transformer=Pipeline(steps = [
        ("imputer",SimpleImputer(strategy="most-frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore",sparse_output=False))
     #ohe-OneHotEncoder
    ])

    #Combine the pipelines
    transformers=[]
    if cat_cols:
        transformers.append(("cat",cat_transformer,cat_cols)) #this handles null columns
    if num_cols:
        transformers.append(("num",num_transformer,num_cols))
    preprocessor = ColumnTransformer(transformers=transformers,remainder="drop",verbose_feature_names_out=False)    
    return preprocessor

#Train - test 
def split_data(df:pd.DataFrame):
    df=df.copy()
    #if target column is missing
    if TARGET_COL not in df.columns:
        raise KeyError(f"Target Column {TARGET_COL} is not found in DataFrame columns: {df.columns.to_list()}")     #Exception Handling
    
    X=df.drop(columns=[TARGET_COL])
    y=df[TARGET_COL]

    X_train, X_test,y_train,y_test=train_test_split(X,y,test_size=TEST_SIZE,random_state=RANDOM_STATE,stratify=y)
    return X_train, X_test,y_train,y_test

print("Preprocessing is executed")
















