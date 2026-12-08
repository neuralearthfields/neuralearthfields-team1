#!/bin/bash
# Endspiel: aktuelle Stände nach stand/<TAG>_* sichern und drei Kandidaten gepaart gegen genau-4 vergleichen (parallel).
# Aufruf auf marvin aus emb/: bash w160/endspiel.sh <TAG>   -> gibt Job-IDs aus; Ergebnisse in logs/w160_vgl_<id>.log
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; T=${1:?TAG}; M=w160/modelle; S=w160/stand
# neueste Läufe bevorzugen: Fortsetzungen (…c) vor den Originalen
X2=x2_8; [ -f $M/x2_8c_e0.pt ] && X2=x2_8c; XB=x2b8; [ -f $M/x2b8c_e0.pt ] && XB=x2b8c; X4=x4_8; [ -f $M/x4g_e0.pt ] && [ -n "${MIT_X4G:-}" ] && X4=x4g
for s in ${X4}_e0 ${X4}_e1 ${X4}_e2 ${X4}_e3 ${X2}_e0 ${X2}_e1 ${XB}_e0 ${XB}_e1 g1; do cp $M/$s.pt $S/${T}_$s.pt && cp $M/$s.json $S/${T}_$s.json; done
for s in ${X4}_e0 ${X2}_e0 ${XB}_e0 g1; do echo "$s $(grep -o '"schritt": [0-9]*' $S/${T}_$s.json | tail -1)"; done
G4="$S/z2_x4_e0:i8 $S/z2_x4_e1:i8 $S/z2_x4_e2:i8 $S/z2_x4_e3:i8 $S/z2_x2_e0:i8 $S/z2_x2_e1:i8 $S/z2_g1"
X48="$S/${T}_${X4}_e0:i8 $S/${T}_${X4}_e1:i8 $S/${T}_${X4}_e2:i8 $S/${T}_${X4}_e3:i8"; X28="$S/${T}_${X2}_e0:i8 $S/${T}_${X2}_e1:i8"; XB8="$S/${T}_${XB}_e0:i8 $S/${T}_${XB}_e1:i8"
echo "K1 $(sbatch --parsable w160/vgl_frei.sh --a $X48 $X28 --b $G4)  # x4_8 + x2_8"
echo "K2 $(sbatch --parsable w160/vgl_frei.sh --a $X48 $X28 $S/${T}_g1 --b $G4)  # x4_8 + x2_8 + g1"
echo "K3 $(sbatch --parsable w160/vgl_frei.sh --a $X48 $XB8 $S/${T}_g1 --b $G4)  # x4_8 + x2b8 + g1"
