#!/bin/bash
# Endspiel 2: Stände sichern und die Zweige (a) x4g + g1, (b) x4_8c + x2_8c + g1, (c) x4_8c + x2_8c gepaart gegen genau-5 vergleichen.
# Aufruf auf marvin aus emb/: bash w160/endspiel2.sh <TAG>
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; T=${1:?TAG}; M=w160/modelle; S=w160/stand
for s in x4g_e0 x4g_e1 x4g_e2 x4g_e3 x4_8c_e0 x4_8c_e1 x4_8c_e2 x4_8c_e3 x2_8c_e0 x2_8c_e1 x2b8c_e0 x2b8c_e1 g1; do cp $M/$s.pt $S/${T}_$s.pt && cp $M/$s.json $S/${T}_$s.json; done
for s in x4g_e0 x4_8c_e0 x2_8c_e0 x2b8c_e0; do echo "$s $(grep -o '"schritt": [0-9]*' $S/${T}_$s.json | tail -1)"; done
G5="$S/e1_x4_8_e0:i8 $S/e1_x4_8_e1:i8 $S/e1_x4_8_e2:i8 $S/e1_x4_8_e3:i8 $S/e1_x2_8c_e0:i8 $S/e1_x2_8c_e1:i8"
XG="$S/${T}_x4g_e0:i8 $S/${T}_x4g_e1:i8 $S/${T}_x4g_e2:i8 $S/${T}_x4g_e3:i8"; X4="$S/${T}_x4_8c_e0:i8 $S/${T}_x4_8c_e1:i8 $S/${T}_x4_8c_e2:i8 $S/${T}_x4_8c_e3:i8"
X2="$S/${T}_x2_8c_e0:i8 $S/${T}_x2_8c_e1:i8"; XB="$S/${T}_x2b8c_e0:i8 $S/${T}_x2b8c_e1:i8"
echo "a $(sbatch --parsable w160/vgl_frei.sh --a $XG $S/${T}_g1 --b $G5)  # x4g + g1 (3,89 GB)"
echo "b $(sbatch --parsable w160/vgl_frei.sh --a $X4 $X2 $S/${T}_g1 --b $G5)  # x4_8c + x2_8c + g1 (4,07 GB)"
echo "c $(sbatch --parsable w160/vgl_frei.sh --a $X4 $X2 --b $G5)  # x4_8c + x2_8c (3,22 GB)"
echo "d $(sbatch --parsable w160/vgl_frei.sh --a $XG --b $G5)  # x4g allein (3,04 GB)"
echo "e $(sbatch --parsable w160/vgl_frei.sh --a $X4 $XB $S/${T}_g1 --b $G5)  # x4_8c + x2b8c + g1 (4,07 GB)"
