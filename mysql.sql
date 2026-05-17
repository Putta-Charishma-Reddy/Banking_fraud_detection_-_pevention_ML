CREATE DATABASE banking_fraud_db;
USE banking_fraud_db;

CREATE TABLE transactions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    transaction_id VARCHAR(50),
    Group_name VARCHAR(50),
    Per1 FLOAT, Per2 FLOAT, Per3 FLOAT, Per4 FLOAT, Per5 FLOAT,
    Per6 FLOAT, Per7 FLOAT, Per8 FLOAT, Per9 FLOAT,
    Dem1 FLOAT, Dem2 FLOAT, Dem3 FLOAT, Dem4 FLOAT, Dem5 FLOAT,
    Dem6 FLOAT, Dem7 FLOAT, Dem8 FLOAT, Dem9 FLOAT,
    Cred1 FLOAT, Cred2 FLOAT, Cred3 FLOAT, Cred4 FLOAT, Cred5 FLOAT, Cred6 FLOAT,
    Normalised_FNT FLOAT,
    geo_score FLOAT,
    qsets_normalized_tat FLOAT,
    instance_scores FLOAT,
    lambda_wt FLOAT,
    prediction INT,
    fraud_probability FLOAT,
    prediction_time DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Optional: Table to save model training history
CREATE TABLE model_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    model_name VARCHAR(100),
    accuracy FLOAT,
    roc_auc FLOAT,
    training_time DATETIME DEFAULT CURRENT_TIMESTAMP
);
select * from transactions;
select * from model_history;
