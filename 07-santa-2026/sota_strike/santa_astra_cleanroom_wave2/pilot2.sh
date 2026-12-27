source env.sh
bash build.sh
./wave "$src/anneal.cfg" .48 901743 0.53 .08 deep0.raw deep1.raw tri.raw <warm.cases >warm.raw 2>warm.log
