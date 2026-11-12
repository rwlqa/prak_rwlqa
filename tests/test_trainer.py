from adaptive_mid.experiment.trainer import ControllerTrainer

def test_train_classifier_uses_mean_delta_and_validation_cost():
    rows=[]
    for seed, delta in ((1,-1.0),(2,3.0)):
        rows.append({'status':'ok','case_id':'train','checkpoint':6,'seed':seed,'action':'continue','delta':delta})
        rows.append({'status':'ok','case_id':'train','checkpoint':6,'seed':seed,'action':'fresh_10','delta':0.0})
    labels=ControllerTrainer.labels(rows,epsilon=.1,cost_table={'continue':1.0,'fresh_10':10.0})
    assert labels[('train',6)]==5  # mean continue delta is +1, so reference wins
