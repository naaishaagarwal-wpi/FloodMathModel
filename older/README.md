historical.csv is the data to train model on
    includes predictor values (R values)
    exposure value (housing because model should predict claims per 1000 houses -- already in code)
    target value for gam: number of claims

make threshhold on this dataset

use gam2.py to train the model (just input the new threshold dataset)

use future2.py to apply the model to the future data (apply it to historical_plus... file which has future values)

you can apply the sensitivity.py in future2.py (not a completed code but maybe you can copy the sensitivity code into the future2 file and then smooth it out wiht our friend CHAT)

apply claim_loss.py to the historical.csv in order to get updated claim_loss function (you need to update the report with this new function -- just change numbers)

apply this new model to predict_loss with the predicted outputs from future2.py so that we get future loss -- I NEED THIS FOR RISK ANALYSIS SO LOCK IN AND GET HERE

