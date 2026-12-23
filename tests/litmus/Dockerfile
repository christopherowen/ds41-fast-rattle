# The two model checkers, built from pinned sources. Nothing else is needed at run time, and no network.
#   docker build -t ds41-ptx-litmus:3 tests/litmus
FROM maven@sha256:93b8a14ea2f412782e4e842651273b4d903e35cc496284f178fbbe2d67d00976

# Dartagnan 4.5.0 (Dat3M)
RUN git clone --quiet https://github.com/hernanponcedeleon/Dat3M.git /opt/dat3m \
 && git -C /opt/dat3m checkout --quiet 0d5699085d91bca932d20e535e6f9aabb31732ed \
 && (cd /opt/dat3m && mvn -B -q -ntp clean install -DskipTests) \
 && rm -rf /root/.m2/repository

# nvlitmus: NVIDIA's own model of PTX 7.5, written in Alloy. The sed mends one line. As published, a fence has no
# proxy, so it never takes part in a release or acquire pattern, although the model lists it there (README.md).
ADD --checksum=sha256:a3b43e8ec9967947aea2d5101bd96b3c4eb0d81eb3dc9bba41cc9649349c690a \
    https://github.com/AlloyTools/org.alloytools.alloy/releases/download/v5.1.0/org.alloytools.alloy.dist.jar \
    /tmp/alloy.jar
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 python3-pip > /dev/null \
 && python3 -m pip install -q --break-system-packages lark-parser==0.12.0 \
 && git clone --quiet https://github.com/NVlabs/mixedproxy.git /opt/mixedproxy \
 && git -C /opt/mixedproxy checkout --quiet 0807da29ac98d86a44179a65d430b78532e662b5 \
 && sed -i 's/ & proxy\.~proxy$/ \& (proxy.~proxy + Fence->univ + univ->Fence)/' /opt/mixedproxy/alloy/ptx.als \
 && git -C /opt/mixedproxy diff --shortstat | grep -q "1 insertion.*1 deletion" \
 && install -m 644 /tmp/alloy.jar /opt/mixedproxy/alloy/org.alloytools.alloy.dist.jar && rm /tmp/alloy.jar \
 && (cd /opt/mixedproxy/alloy && javac -nowarn -cp .:org.alloytools.alloy.dist.jar RunAlloy.java)

ENV DAT3M_HOME=/opt/dat3m LD_LIBRARY_PATH=/opt/dat3m/dartagnan/target/libs HOME=/tmp
WORKDIR /tmp
ENTRYPOINT ["/bin/bash"]
