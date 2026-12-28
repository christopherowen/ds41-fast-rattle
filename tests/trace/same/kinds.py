# `mover/src/kinds.rs`: memory for the weights, sorted by the kind of its pages, in the phase `load`. After each launch
# the stand-ins say which pages it has read, whatever the numbers in its list count from.

TIMES, PER_PAGE = 4105, 1024

for cpp, rust in [('range1', 'kinds'), ('stream1', 'kinds'), ('event1', 'kinds_from'), ('event2', 'kinds_to'),
                  # The range of the weights has no name if a call fails before they come.
                  ('range5', 'range8'),
                  # Afterwards for `log_speed`.
                  ('stream2', 'kinds'), ('event3', 'kinds_from'), ('event4', 'kinds_to')]:
    same.name(cpp, rust, phases='load')

THERE = "what the kernel leaves has its place from the start, and not from the first launch on"
same.only('cpp', r'^allocate device device\d+ 33096$', THERE, 'load')
same.only('rust', r'^allocate device kinds_noted ', THERE, 'load')
same.line(r'^(fill-async device\d+ 0) 33096 ', r'\1 33032 ', "nobody uses the last eight numbers")
same.only('rust', r'^(allocate|free) pinned kinds_', "ds41-fast copies the lists and the times from and to memory that "
          "isn't pinned", 'load')
LISTS = "the numbers of the pages count from the start of the range, and not from address 0"
same.line(r'(?<=<- )host \d+ = \w+(?= on kinds$)', 'host', LISTS)
same.host(r'\bkinds_pages_here \d+ = \w+', LISTS)
same.host(r'\bkinds_times\b', "ds41-fast copies the times to memory that isn't pinned")
same.anywhere(r'^free kinds$', "the stream goes before the buffers", 'load')
for side in 'cpp', 'rust':
    same.only(side, r'^read 217 sets of 128 pages: ', "`log_speed` has other random numbers. It is only for the log",
              'load')

@same.launch('read_tests_kernel')
def read_sets(l):
    l.built_in('all pages are read alike', {3: 10, 4: 511, 5: 0})
    pages, tests, per_test, *_, counter, times, seen = l.arguments
    tests, per_test = int(tests), 1 << int(per_test)
    # `log_speed` reads the whole pages of the weights. In memory that isn't sorted, they begin somewhere in it.
    memory = 'kinds' if per_test == 2 or tests < 128 else 'embed.weight+~'
    return 'read_sets', [memory, '~', pages, tests * per_test, counter, 16, times, TIMES, seen, 32, tests, per_test]
