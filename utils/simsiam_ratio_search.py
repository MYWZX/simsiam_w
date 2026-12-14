"""Fixed-mass four-relation objective ratios; historical defaults preserved."""
import math

PROTOCOL='projection_only_v1_v2_simsiam_ratio60_v1'
KEYS=('lambda_img_siam','lambda_img_answer','lambda_img_prompt','lambda_prompt_answer')
NAMES=('image_image','image_answer','image_prompt','prompt_answer')
BASE=(.15,.20,.25,.05)
WEIGHTS={
    'control':BASE,
    'ii125':(.125,.210,.2625,.0525),
    'ii175':(.175,.190,.2375,.0475),
    'prompt275':(.15,.175,.275,.05),
    'answer225':(.15,.225,.225,.05),
    'pa025':(.15,.2125,.2625,.025),
    'pa075':(.15,.1875,.2375,.075),
}
MASS=.65


def effective_weights(train):
    values=(float(train.get('lambda_quality_view_siam',train.get('lambda_img_siam',1.))),
            float(train.get('lambda_img_answer',1.)),float(train.get('lambda_img_prompt',1.)),
            float(train.get('lambda_prompt_answer',.5)))
    if train.get('main_pretraining_protocol')==PROTOCOL:
        if (any(not math.isfinite(v) or v<=0 for v in values)
                or not math.isclose(sum(values),MASS,rel_tol=0,abs_tol=1e-12)
                or 'lambda_quality_view_siam' in train):
            raise ValueError('Ratio search requires four positive weights with total0.65 and no I-I override')
    return values


def record(train):
    values=effective_weights(train)
    return dict(zip(NAMES,values))
