# SPDX-License-Identifier: Apache-2.0
import os
R144,B144,C144=map(int,os.getenv('SHAPE144','11_127_35').split('_'))
A144=76+R144*B144
assert A144%16 in (0,1,13) and (A144+15)//16<=94

