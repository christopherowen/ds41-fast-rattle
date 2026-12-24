# What differs everywhere.

same.only('rust', r'^ask ', "`Log` asks whether a stream or an event is done, which changes nothing")

for side in 'cpp', 'rust':
    same.only(side, '.*', "the mover's process ends, and the driver takes back what it had", 'stop')
