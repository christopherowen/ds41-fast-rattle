# What differs everywhere.

same.only('rust', r'^ask ', "`Log` asks whether a stream or an event is done, which changes nothing")

# Whoever ports the first product takes this out, and warms the shapes up at the start.
same.only('cpp', r'^multiply d_\S+ \d+x(256|512|1024|2048|4096|8192|16384)/',
          "cuBLASLt isn't called yet, and these warm it up at the start")

for side in 'cpp', 'rust':
    same.only(side, '.*', "the mover's process ends, and the driver takes back what it had", 'stop')
