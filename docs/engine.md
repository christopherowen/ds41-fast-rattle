# The engine

This is the plan of the program that ties the proved parts together. What isn't there yet is marked so.

## Processes

Each rank runs two processes, and rank 0 a third one.

| Process | Language | What it does |
| :--- | :--- | :--- |
| `engine` | Rattle | Rank 0 serves HTTP and decides everything. The others pass on what rank 0 says. Only `ppoll` waits. Rank 0 reads large requests on [threads](#requests-on-threads-of-their-own) |
| `mover` | Rust | Drives the GPU, the ring and the disk ([mover/README.md](../mover/README.md)) |
| `pictures`, on rank 0 | Rust | Reads the pixels of images |

They talk through pipes. A small script starts them and connects the pipes. If the engine or a mover ends, the others see
the end of a pipe and end too. Then the script starts all ranks again. Nothing of the GPU's memory outlives its mover, so
all prompts begin anew after that.

`pictures` only runs if rank 0's pack has the image model. If it ends, the engine goes on without it. Requests with images
get an error from then on, and all others are answered as before.

| File of the engine | To or from |
| :--- | :--- |
| 3, 4 | orders to the mover, and its answers |
| 5, 6 | images to `pictures`, and their patches. Only rank 0 has them, and only with `--sees 1` |

## One order at a time

Rank 0 decides, and says it as an order (`orders`). It sends every other rank the very words that it gives its own mover.
So all four movers get the same orders in the same sequence. Only the first one, `Load`, differs: it names the rank and
its pack. `Experts` goes to all as well, but only rank 0's mover knows the answer, and the others say that they have
none. No rank decides anything that another one could decide differently. In ds41-fast each rank keeps tables of its own
and decides alike, and much of its protocol checks that they still agree.

- Rank 0 writes the order to the links and to its own mover, and goes on serving HTTP.
- Its own mover can't end a pass before the others take part in it. If the GPU of any rank hangs, those of all others wait
  for it. So rank 0's own mover has a deadline, 60 s for a pass. Once that answers, the others have 30 s.
- The next order goes out only after all have answered this one. If any says `Failed`, or is silent, the engine ends.
  Without an order nobody can be late.
- What goes out as one order may be several in a row, see below.
- After each order, rank 0 looks once at its clients and at the word to stop, also if the answers are there already. The next
  order needs a value that only this look makes (`engine/src/look.rt`). While it waits for the other ranks' answers, it does
  nothing for clients who have sent nothing.
- Rank 0 may be busy itself until after a deadline, with a long request for example. So it looks at the answers once more
  before it calls a rank late, and its wait always looks, even if its deadline is over already.
- Before a rank gives a `Map` to its mover, it looks how much memory is available (`/proc/meminfo`). If less than the
  floor would be left, it says `Full` itself, and its mover never hears of the order.
- `Full` from any rank counts as `Full` for all. Then rank 0 sends an `Unmap` for the same slabs. A rank that said `Full`
  has nothing to give back, so it answers that one itself too: the mover takes an `Unmap` only for slabs that it mapped.
- The answers of the other ranks have no tokens, since only rank 0 has the last word on them. They say how much memory
  is available there.

`crew` decides this. Its contract: what the movers of any two ranks were given is the same, up to the last order that
one of them hasn't got yet, but for `Load`, and each `Map` that one of them had no memory for, with its `Unmap`. After
those two all ranks have the same slabs again. `ranks` has the loops around it, `guide` for rank 0 and `follow` for the
others. Their contract is about the bytes in the pipe to a rank's mover: at every moment they are a front of the orders
that `crew` gives it. `pipes` has the calls for that.

### Several orders in one message

Many orders are only ever answered with "done": what a pass cuts, which pages go, what is kept or restored. The
engine needs nothing from such an answer. So it collects them, and they go out in one message with the next order whose
answer it does need, such as `Run`, `Draft` or `Choose` (`Row` in `orders`). The mover carries them out in turn and answers
once, with the answer of the last one. That saves the way to the mover and to all ranks and back for each of the others.
ds41-fast does this for one pair: what is cut goes along with the next draft (`DS41_CTRL_COALESCE_TRUNC`).

| Kind | Order | Words | Answer |
| :--- | :--- | :--- | :--- |
| 57 | `Row` | how many orders, and for each its kind, how many words it has, and these | that to the last one |

- `Load`, `Map`, `Unmap`, `Warm`, `Look` and `Stop` always go alone. A rank may have no memory for a `Map` or a `Look`, `Warm`
  says how long it took, and the others change what a rank may still do at all.
- A row has at most 64 orders. They have fewer than 65,536 words together, not counting the pass at its end. A long row would
  only make the movers begin later.
- Nothing waits for company. If the loop has nothing more to say, or the next order can't join, then what is there goes out.
- If an order in a row fails, the mover answers that, and the engine ends, as with any other order.

It is proved that the orders of each message are exactly the steps that `stage` and `shown` have taken, one after another and
none left out (`In_turn` in `drive/specs/Turns.antt`), that a row's words are those of its orders one behind the other
(`in_a_row` in `orders`), and that all but the last are of the kinds that are only answered with "done". Whatever `next` gives
can be written as one message, a row too (`sends` in its contract). `crew`, `ranks` and the cards know nothing of this: for them
a row is an order like any other.

An order that waits isn't forgotten either. All that waited before `next` are in its message or still wait, and none passes
another (`Among` in `drive/specs/Queue.antt`). A message stops only for a reason (`Stops` in `drive/specs/Stops.antt`): the
next order waits, an answer is needed, there are 64, the only one is long, or no slot has a request. So an order that is
made and put off within one step can't get lost, and nobody waits for the mover once more than needed. `next` says that
there is nothing to do only when no slot has a request. Requests may still wait for one then.

### Orders over the network cards

An order gets to the mover of another rank by way of rank 0's engine, TCP, and that rank's engine. Rank 0's mover has it
sooner, and then waits for the others in its first sum. So it also sends each order to the other movers as a message over the
network cards, before it begins. They watch for that for 2 ms after each answer, and carry out what comes first
(`mover/src/early.rs`). It needs what `Start` says: that all ranks can send messages.

This changes nothing in what the engines do or in what is proved about them. The engine's copy still decides: a mover only
answers when it has both and all their words are the same, and otherwise it says so and ends. So what can go wrong with
the message can stop the engine, and never make a rank answer for something that its engine didn't order. If rank 0's
mover can't carry out an order, it says so, and ends only after the messages have gone out. Otherwise the others would
wait 5 seconds for theirs, and say that it didn't come instead of what is wrong. In a ring of cables the message to rank 2
passes through a neighbour. If that one stops, then rank 2 says so too, and the neighbour's reason is the right one.

`Load`, `Map`, `Unmap` and `Stop` don't go that way, and neither does an order that is longer than a message. A message
has up to 320 KiB at a switch and 4 KiB in a ring of cables. The answers all go over TCP: the next order comes only when
rank 0 has them. In the C++ the workers don't answer, and rank 0 goes on when its own pass is done.

An order that all ranks get, but only over TCP, can reach one of them seconds later than the others, for example if
`DS41_PEERS` is a Wi-Fi network. Those would begin, and give up after the 5 seconds that an operation of the ring may take.
So all movers first meet on the ring, before they carry out such an order, and wait up to 30 seconds for the last one
(`Ring::wait_for_all`, in place of `late_command_vote_locked` in ds41-fast v0.20.1). `Load`, `Map`, `Unmap` and `Stop` need
no meeting. No rank waits for another one in them, or, in `Load`, much longer anyway.

Nobody has measured on Sparks yet how much time this saves.

A rank that has done `Stop` ends, perhaps before others have answered. So nobody listens to it any more, and its closed
socket isn't an error.

## How the ranks connect

The movers send their bytes by RDMA, but none of them opens a socket, and none decides whether the four fit together. Each
engine does the same in `ranks::ring`, after all movers have answered `Load`. Only rank 0 knows when that is, so it sends
the others an empty message then. All words of a message count here, also the first two.

```
let mut meeting = cards::Meeting::new(cpu, cables);     // DS41_PIN_CPU, as ds41-fast reads it
let mut order = cards::open(&net)?;                     // DS41_VERBS or DS41_SPARKNET_MAP. Nothing if these can't be right
loop {
    // Write `order` to the mover. `cards::front` finds the answer in the bytes from its pipe.
    // If the mover ends or is silent, `answer` is empty. The others have to hear of that too.
    let told = meeting.tell(answer);
    let all = links.gather(told, deadline)?;            // each rank tells as many words, whatever its mover said
    match meeting.hear(all) {
        Step::Give(next) => order = next,
        Step::Ready { messages } => break,              // from here on rank 0 gives the orders
        Step::Stop(troubles) => return,                 // the same list on all ranks
    }
}
```

| | The mover gets | It answers with | Then all ranks look |
| :--- | :--- | :--- | :--- |
| 1 | `Open`: which two network cards, and which address of theirs | `Opened`: its addresses, keys and sizes | that each says the rank that it is, that the slabs have the same layout, that all cut what they send at the same places, and that no two have the same address |
| 2 | `Connect`: what all four said | `Connected`: which ranks it can exchange messages with | whether every rank can with every other one. Else none uses messages |
| 3 | `Start`: whether there are messages, and the CPU of its main thread | `Started`, once it has heard from all others over the ring | nothing more |

If cables connect the ranks in a ring, without a switch, the order `OpenCables` takes the place of `Open`. It names a file
that says which card leads where, and the answer has 207 words in place of 105: the library SparkNet, which knows the way
around the ring, tells the others some things of its own. All else is the same.

All ranks hear the same words and decide by the same function, `hears` in `cards/specs`. So they are always at the same step,
and if one can't go on, all stop, with the same reasons. `cards/proofs/Together.antt` has what follows from that.

## What an engine knows

`drive` is a machine without any system calls. It gets events, and gives orders and what the requests get.

| Event | From | What may come of it |
| :--- | :--- | :--- |
| A request, already read and turned into tokens | `desk` | It is queued, or refused |
| A request isn't wanted any more | `desk` | Its slot ends after the pass that runs now |
| An answer | the movers | Tokens for requests, and the next order |
| Time, and how long the streams can wait | `desk` | The next piece is shorter |

Between two orders it does these things, in this order:

1. Ends requests that were cancelled. Their slots are parked, or start over (`serve::cancel`).
2. Admits requests from the queue, first come first served. `begin` says what each can start from, `serve::submit` picks
   the first choice that fits, and `slabs` which memory has to be there. The orders that follow from it are queued.
3. Sends what is queued: `Unmap` and `Map`, `Forget`, `Reset`, `Restore`, `Replay`, `Cut`, `Keep`, `Sample`, `Ahead`. All but the
   first two wait for the next order that has an answer, and go out [in one message](#several-orders-in-one-message) with it.
   The same holds for the orders below.
4. Otherwise, if a slot writes, and one has written since this was last asked, `guesses` says what the next pass may check:
   copies from the text, or what the drafter thinks. For that `Draft` goes out first. Its answer holds until the slot
   writes again, whatever comes between: requests that come and go, or some layers of a long prompt. For a slot that
   writes alone, `Follow` may ask the drafter once more.
5. Then asks `step` what runs, with these drafts. Then comes `Run`, with the message that `lead` writes. If a request with a
   schema or a filter is among them, `Redraw` or `Weigh` may follow. After that comes `Shorten`, which says how many of the
   drafts stay. It goes out with the next `Draft` or `Run`. `guesses` hears what became of the drafts. A slot that writes
   alone may also try [another token beside its drafts](drafts.md#a-pass-with-a-branch), with `Fork` before the pass and
   `Join` after it, and `Experts` says where its rows went.

Before a chunk of a long prompt it says which one comes next, with `Ahead`: the same prompt's, or after its last one the
first chunk of the prompt that `order` would choose then. So the ranks' disks have the time of a whole pass to find what
those tokens look up. It is a guess, since requests come and go. A wrong one costs reads and changes no answer.

If nothing is queued and nobody runs, it gives memory back (`slabs`), and waits for the next event.

A turn of `step` can need several passes, since the mover computes long and short parts differently, and prompts apart
from slots that write. `forwards` splits it, and puts the answers together again. Each part is in exactly one pass, and
the passes one after another do what one pass with all parts would do. That is proved (`turn-ran`).

`stage` mirrors what the mover has. Each order goes through it first. No order goes out that it doesn't take. That is
proved, as said below, so the engine has no way to say that an order was refused. Each row of a pass has a slot with a
request, and the driver knows how that request's tokens are chosen. All slots that write have up to 192 rows together,
and each has one token that hasn't run and up to 15 drafts. The drafter makes up to eight of them, and the others are
copied from the text. `stage` also refuses orders that the mover would take although the result would be wrong, such as
a draft from a slot whose last drafts nobody has judged. Its comments name each of them. `mover/src/bin/parts/stage.rs`
gives random orders to both, and fails if the mover refuses one that `stage` takes.

It is the same the other way round: no right answer is refused. `Answers_to` in `drive/specs/Answers.antt` says what the mover
may answer to each order. For a pass that is one token for each row that writes, or one for each part at the end of its
prompt, and the words of the order say how many that are (`gives`). After `next` has given some orders, `heard` takes every
such answer to the last of them (`expects` and `takes`). So if the engine ever says "the mover's answer doesn't fit its
order", the mover has done something else than it was told. That the mover's Rust gives that many tokens is tested, and not proved.

These orders depend on others before them:

| Order | When |
| :--- | :--- |
| `Fork` | The slot has no open drafts. The next pass has the slot, with the drafts before each branch, and all rows of all branches. `Join` comes after it, or instead of it |
| `Shorten` that keeps rows | After a pass of slots that write, and before the next pass of any slot. That one writes over what the mover needs for it |
| `Experts` | After a pass of slots that write, of up to 64 rows, and before the next pass. Others may come between |
| `Follow` | After a `Draft` for one slot. Only `Map`, `Unmap`, `Experts` and another `Follow` may come between |
| `Redraw`, `Weigh` | For rows of the last pass, if its slots write. Only `Map`, `Unmap`, `Experts`, `Follow` and more of the same may come between. Or for the state after a slot's last row, whenever `Choose` could ask for that one |
| The rest of a chunk that has stopped | It says the same of the chunk again. Meanwhile only passes of other slots that write run |

The orders for images are below, under "Pictures", and more about `Redraw` and `Weigh` is under "Which tokens may come".

`serve` proves that the tokens of each request are those that the model gives one at a time, if the GPU does what a pass
says. So `drive` has to show four things, and these are its contract:

- Each order that it gives is one that the mover takes in its state. `specs` has that state: which slabs are mapped, which
  slots have open drafts or branches, how long each slot is, and which checkpoints there are.
- The rows, tokens and pages of a `Run` are exactly the parts of the pass that `serve` planned, and the answer to it gives
  each part its own tokens.
- Copies of pages go out with the first pass after the change that needs them, before anything writes there. The mover
  makes them one after another, so one may read what another has written. Until then their slabs keep their memory.
- It never waits for an event that can't come: while any request is left, there is an order on its way.

## What a request begins with

`begin` holds what the engine remembers of each slot beside its text and pages: its checkpoint, what is known of the
kernels that computed its entries (`resume::known_after`), and its salt. For a prompt it lists the choices, the best
first. `begin/specs/Mover.antt` has what the mover has of each slot, and `Fits` in `begin/specs/Lib.antt` says that this
is always what a slot with this text and salt has to have.

`stage` has a model of the mover, too, which counts tokens and doesn't know them. `begin/lemmas/Agrees.antt` shows that
the two fit together: they agree before the first order, and while they agree, `stage` takes every order that `begin`
makes before a pass, and they agree after it.

A turn's passes and the `Shorten` behind them leave them in agreement as well: `turn-agrees` in `begin/lemmas/Turns.antt`. It
says that if `stage` takes them, there is a `World` with which it agrees, and that this one is what `Pasts::ran` was
promised (`Passes`). So the orders after a pass start from where the ones before it ended. This holds for a turn whose
`Run`s have the rows of its parts, each once (`All_sent`), and whose `Shorten` says what the slots have (`Settles`).
The driver is proved to do both:

- `shortened` in `drive/src/flying.rt` makes that `Shorten`: each part with drafts is in it, once, with as many tokens as its
  slot has now.
- `depart` in `drive/src/lib.rt` begins a turn. If what is remembered of the slots is so (`Fits`), its passes together have
  each part of the plan once, with the slot's own tokens (`Flies` in `drive/specs/Sent.antt`), and `heard` keeps them so.
  `fly` sends the pass that is next, all of it. `turn-sent` in `drive/proofs/Sent.antt` concludes that the `Run`s of a turn
  have `All_sent`, and that only a pass that gives tokens ends a prompt.

The piece of a chunk that stops between two layers leaves both in agreement too, and what is remembered of the slots stays so
(`piece-agrees`).

A turn with [branches](drafts.md#a-pass-with-a-branch) has a `Fork` before its pass and a `Join` behind it. `begin/lemmas/Tried.antt`
shows that these leave both in agreement too, and that nobody misses what was in the branches' slots:

- `won-turn`: a branch wins. The slot then has the state after as many tokens as the `Join` says, and these are the request's.
- `lost-turn`: none does. It is as if the part had run alone, and the `Shorten` says how many of its own drafts stay.

What these need, the driver does (`drive/proofs/Split.antt`). `turn-split`: the `Fork` and the `Run` have the same branches, in
slots that nobody has, and the only part of the plan. `turn-ends`: the `Join` names the branch that the request's tokens came
from, with the right count. If the rows of that branch had numbers that aren't any, it names none, and the request has ended.

The end of a turn is proved as a whole (`Lands` in `drive/specs/Fitting.antt`). `Books::land` gives the tokens, stops requests
whose grammar has all of its text or can't go on, and says to the mover what stays. If what was remembered of the slots before
the turn was so, it is so again after it, for the engine as it is then and for the mover after all of these orders. The same
holds for `Books::tidy`, which clears up after requests that have ended.

Between two turns the driver ends requests that nobody wants any more, lets others begin, wait and begin anew, and gives memory
back. `Books::prepare` and `Books::make_room` are proved to keep all of this right (`Matches` in `drive/specs/Matches.antt`):
if what is remembered of the slots is so, and `stage` agrees with the mover, then the orders that wait afterwards are ones that
the mover may take, one after the other (`Told` in `begin/specs/Told.antt`), and after them what is remembered is so again. No
slot that a request has is open then, other than that of a chunk that has stopped between two layers. `told-agrees` in
`begin/lemmas/Told.antt` adds that `stage` still agrees with the mover after them.

A request may only end while no other order waits, or `stage` would give the wrong length for its slot. `prepare` keeps to that,
and its proof needs it (`agreed-again` in `drive/proofs/Preparing.antt`).

These theorems are joined to one about the whole time that the engine runs: `Steps` in `drive/specs/Steps.antt`. It is a part of
`Drive` itself (`ghost steps`), so there can be no driver for which it doesn't hold. `Drive::new` proves it for a mover that has
only loaded, and `next` and `heard` prove it again for each order and for each answer. It says that some `World` fits what is
remembered, and that `stage` agrees with it, whatever the driver is doing:

| What it is doing | What holds |
| :--- | :--- |
| Nothing (`Rests`), or a chunk that may stop between two layers (`Layers`) | The orders that wait lead from what the mover has now to what is remembered (`Settled` in `begin/specs/Settled.antt`). While an order for memory has no answer yet, `stage` agrees already, so the slabs can be given back |
| The passes of a turn (`Turn`) | What was remembered fitted when the turn began, and `stage` has seen the `Run`s of its first passes since, each once and in turn. Only what the Engram is to read comes before the first one, and nothing between them |
| The pass of a turn with branches (`Tries`) | The `Fork` waits, or it has gone out, and the `Run` behind it has the same branches |
| The question for the experts, or which tokens stay (`Asks`) | All passes of the turn have run, and nothing but these questions comes before the turn ends. The rows that `redraw` asks about are rows of the last pass, or the last ones of their slots |

While a slot has a request, something can always run. A planned turn has a part for somebody, a chunk that has stopped is still
there, and a turn with passes left has a next one (`Has_more` in `drive/specs/More.antt`, `ghost more` in `Drive`). The driver
once had a message for the other case, that requests were left and nothing could run. No such message is needed any more.

`stage` takes every order that isn't a `Run`, and so does `shown`, which knows the pictures. So the driver needs no way out for
the case that one of them doesn't (`tell` in `drive/src/lib.rt`, `ghost taken` in `Drive`).

- For memory, checkpoints, prompts that begin or go on, the choice of a first token, rows that draw again or are weighed, and the
  question for the experts, that follows from what the driver remembers.
- For drafts, branches and pictures the driver asks both first, and there is always a way on if one says no: the slot doesn't
  draft, the drafter's plan stays as it is, the pass has no branch, or the request with the picture ends.
- `Join` and `Shorten` end a turn. `Join` names a branch only if its rows ran, and never more of them than ran. A `Shorten` may
  only name slots of the last `Run`, and a turn can have several. `forwards` puts all slots that write into the last one, and
  nobody else (`Writers_last` in `forwards/specs/Turn.antt`), and only these have drafts. So each slot of a `Shorten` ran just
  before it, with the rows that the driver counts from (`drive/proofs/Shortening.antt`).

For a `Run`, `stage` asks five things: that the pass has the right form (`asked_well` in `stage/specs/Lib.antt`), that it has the
branches that were ordered, that the pages of its copies have memory, that its slots have all
rows that it needs (`prompts_go_on`), and that they are where it begins (`half_takes` for a chunk that has stopped, `part_takes`
for all others). All of this is proved, so nobody looks at any of it while the
engine runs (`Stage::run_held`, `drive/proofs/Formed.antt`, `drive/proofs/Going.antt`, `drive/proofs/Spelled.antt`):

- **It has some rows, and as many as the mover takes or fewer.** The settings never ask for more (`Takes_all` in
  `drive/specs/Sizes.antt`). A part's rows that run again count, and so do its drafts.
- **Each slot is there once.**
- **A pass that makes tokens has all layers and up to 192 rows.** The end of a chunk has only parts that read their prompts, so
  such a pass never begins at a later layer.
- **A pass ends a prompt only if its rows reach the end.**
- **Only a chunk with 640 rows or more stops between two layers, and only where the mover can.** Its rows are counted when it
  stops (`cut-long` in `drive/proofs/Chunk.antt`), and stay as they are until its last layer has run. The least number of rows
  comes from the settings, and nothing changes it later (`ghost paced` in `Drive`).
- **It has just the branches that were ordered.** For a turn without any, that holds before each pass, not only before the first
  (`drive/proofs/Midway.antt`). For one with branches, see below.
- **The pages of a copy exist, are two different ones and have memory.** They have had it since the copy was owed
  (`drive/specs/Follows.antt`), and a slab with memory for the pool has it for the mover too (`drive/proofs/Covered.antt`).
- **No row is missing that a slot needs.** An earlier chunk of a prompt leaves rows out that only the prompt's end needs. Nobody but
  the slot's own request does that, and never for more than its own prompt (`needs` in `begin/specs/Lib.antt`). Until its prompt has
  run, the request only reads that prompt on, and then the rows are there. No pass of a turn has a slot that another one had, so all
  of this still holds before the last one (`drive/proofs/Enough.antt`).
- **A chunk that has stopped goes on where it stopped.** The mover keeps one, with its rows, its kind, how long its prompt is and
  its next layer. `ghost halves` in `Drive` says at each moment that this is the chunk that the driver has, once all orders that
  wait have gone out (`drive/specs/Halves.antt`). So the next pass takes up just those rows from that layer, or it lets them wait
  and runs only slots that write (`drive/proofs/Resumes.antt`). Only its last piece ends the chunk, or a `Reset` or `Shorten` of its
  slot when its request has gone.
- **Each part begins where its slot is.** Between two turns no slot has drafts that nobody has decided on, and the mover knows the
  last tokens of each slot (`Closed` in `begin/specs`). No pass of a turn has a slot that another one had, so that still holds
  before the last one. A part goes to the end of its request at most, and no request can come past token 1,048,576
  (`ghost short` in `drive/src/request.rt`, `drive/proofs/Places.antt`).
- **Each part has all its pages, and each page has memory.** A request gets the pages for all its tokens when it begins. The pool
  gives out only pages with memory, and takes none back from a slab that has some in use (`drive/proofs/Pages.antt`).
- **Each token is one of the 129,280 that the model has** (`Words` in `vocabulary/specs`). A token comes in at two places, and
  both look at it: `enter` lets no prompt in with another number, and `orders` takes no such answer from the mover. From there on
  each type that holds tokens says it of its own: a text, a request that waits, a guess, a draft, a branch, a part of a pass.

A turn with branches has one pass. Its slot has a row that makes tokens, and nothing else runs. Before it, a `Fork` goes out with
the slots of the branches, and nothing comes between the two. So what `stage` has after the `Fork` is known (`Splits_there` in
`drive/specs/Goes.antt`, `drive/proofs/Parting.antt`), and the pass follows from it (`drive/proofs/Forking.antt`):

- **The slot of a branch is empty, and each branch has its own.** After the `Fork` it is as far as the slot that it comes from,
  plus the drafts before the branch (`fork-leaves` in `stage/lemmas/Branched.antt`). Its first row comes right after that.
- **A branch has all its pages, and each has memory.** It has those of its slot for all rows before it, and free pages for those
  that it writes. A free page has memory, since the pool takes a slab's memory away only together with its pages
  (`drive/proofs/ForkPages.antt`).
- **All rows fit.** There are up to four branches with up to three rows each, beside 16 of the slot itself.
- **No branch has the slot of a picture.** The `Fork` only goes out if that is so, and it is remembered until the pass
  (`Clear_of` in `drive/specs/Shown.antt`).

`shown` asks three things of a `Run`: that a slot that writes has no picture to come, that a row of a picture is in a pass of its
own, and that a picture is there for all rows for pictures that its slot's places cover. The driver asks one more, since the mover
couldn't notice (see "Pictures"): that each row for a picture shows that very picture. All of this
is proved too, so nobody looks (`Shown::run_held`, `drive/proofs/Flown.antt`):

- **Each picture has a place before the pass that needs it.** `ghost shows` in `Drive` says at each moment of each request with a
  slot, and of each of its pictures from the row on where its next pass begins: the driver still owes it, or its place is there, or
  a pass of this turn has just run its last row (`Pictured` in `drive/specs/Pictured.antt`). Before a pass nothing is owed but to
  requests that wait for another one, and those don't run (`Waits_right`).
- **No other place is in the way.** Each place is that of a picture of the request that has the slot now. A slot that is empty
  has none, or an order that takes them away goes out first.
- **A row of a picture is alone**, since the turn is planned so (`shapes_of` in `drive/src/flying.rt`).

`message` writes no order with a list that is too long for its count, with a list that has to rise and doesn't, or with a slot that is
there twice. It is proved that `message` writes every order that the driver makes (`Sendable` in `orders/specs`), in three steps:

- **Each order is made right** (`Made` in `orders/specs`). The slabs that get or lose memory rise, and there are never
  more than 1,048,576. No slot is cut, begun, or chosen for twice, since the parts of a pass rise. At most eight rows
  draw again or are weighed in one order, and the masks have 4,040 words for each. The rows of each picture are as many
  as its size says. Each type that holds orders says it of its own (`ghost made` in `Books` and `Drive`), so it is
  proved where the order is made (`drive/proofs/Making.antt`).
- **What `stage` takes is short enough.** It never has more than 64 slots, and none is longer than 1,048,576 tokens (`Within` in
  `stage/specs`). So a list with something for each slot is short, and so are the tokens to replay (`stage/lemmas/Goes.antt`).
- **A pass is short, too** (`drive/proofs/Saying.antt`, `drive/proofs/Weighing.antt`). It has up to 16,384 rows in up to 64 slots,
  and each slot's four tables have no more pages than a text of 1,048,576 tokens needs. Only the copies of pages could be many,
  since they wait for the next pass. A new request and a branch bring at most four each. From 1,048,576 on a new request
  starts from nothing, which needs no copy (`Others::is_full`). It takes a quarter of a million requests that begin and are
  cancelled before anything runs to get there. In all that is less than half of what a message may have.

What it doesn't say:

- That the driver never stops with an error. One is left: that the mover's answer doesn't fit its order. Then the engine ends.
- That the mover does what `World` and `stage` say. That is tested.

| Choice | From | Orders before the first pass |
| :--- | :--- | :--- |
| The whole prompt is there | A parked slot with a checkpoint at the prompt's end | `Restore`, then `Choose` instead of a pass. If that token doesn't end the request, it begins with this token too, as in the next rows |
| Its start is there, up to a checkpoint | The same, if `resume::go_on` allows it | A new slot that shares the pages: `Reset`, `Restore`. Or the parked slot itself: `Restore` |
| Its start is there, without a checkpoint | A parked slot, or one that runs (`resume::plan`, `resume::donor`) | `Reset`, `Replay` |
| It will be there soon | A slot that runs | It waits (`turn::Hold`), and then begins anew |
| Nothing | | `Reset` |

What `drive` calls, in this order:

1. For a new request, `Pasts::whole`. If it gives something, its orders and a `Choose` go out, and the token that comes
   back is the first of the answer.
2. `Pasts::ways`, then `Engine::submit_text` or `Engine::submit` with `starts` of them, and `Pasts::begins` with the
   choice that it got. For one whose wait is over, the same with `Engine::restart`.
3. Before a pass, `Pasts::firsts` has the most tokens that a slot's next chunk may add. After `Engine::plan`,
   `Pasts::rows` has the parts as the mover has to run them, with the rows that run again. After `Plan::take`,
   `Pasts::ran` has the orders that follow: a checkpoint is made where the prompt ends.
4. After requests have ended, for each of them in the order of the parts: if it ended with `Reason::Fault`,
   `Pasts::fault` with the `Pasts::family` of its slot. Then `Pasts::spoiled`, and `Engine::evict` for each slot that it
   gives. Then `Pasts::crowd` for the slot, and `Engine::evict` for each slot that this gives. In the end `Pasts::ended`
   once. It gives the `Forget` for all checkpoints that nobody can use any more. A cancelled request ends in the same
   way. `begin::limits` makes the limits from `DS41_PREFIX_CHAIN_MAX` and `DS41_PREFIX_CKPT_HOST_MIB`.

`DS41_PREFIX_CHAIN_MAX` is how many parked slots of one conversation there may be. Two slots belong to one conversation
only if one of them got its pages from the other while that one was parked, and that one hasn't been used since.
Requests that ran at the same time don't, even if they have the same pages. So more of these can stay parked than the
limit says. The C++ does the same on purpose.

If the first token that `whole` leads to isn't a number, the request ends without a slot. Then `Pasts::fault` with the
`family` of what `whole` gave, `Pasts::spoiled` with its evictions, and `Pasts::ended`.

All slots with entries in common have the same `family`. After a fault, the whole family is marked, and `ways` and
`whole` never lead to a marked slot. This is the clause `good`: whoever began with whose pages, the slot has no entry of
a request that had a fault, or of one whose entries that request had. A slot is good again when a request begins there
with nothing, or with pages of a good one.

If a request has images, the caller has to say `alone = false` to `ran` for chunks of up to 1024 rows. And it leaves
out each `Share` and `Adopt` after which so few rows are left. The original does that in `checkpoint_gate`.

Off by default in ds41-fast, and not in the engine: the KV files (`shelf`, `recall`) and Layer-20 checkpoints (`store`).
Both are ported, and `begin` is where they would come in. Then a record of a slot has to carry its `family`, and be
dropped with it after a fault. And a slot that begins with a record has to get the family of that.

## Pictures

A picture's rows are computed by the image model, whose weights are in the pack. Only rank 0 runs it. Then all four
ranks get its rows over the ring, as they are, and keep them on their GPUs. So the engine never sees them, and all four
movers get the same words.

| Kind | Order | Words | Answer |
| :--- | :--- | :--- | :--- |
| 40 | `Look` | the picture's number, its rows of patches, its columns of patches, word* | `Done`, or `Full` |
| 41 | `Place` | slot, position of the picture's first row, the picture's number | `Done` |
| 42 | `Discard` | number* | `Done` |

The list of `Look` is the answer of `pictures`: 588 words for each patch, the bits of an `f32`, one row of patches after
the other. `images::plan` has the two counts. `H` and `W` are a third of them, rounded up. The picture fills
`H * (W + 1) + 2` rows of the prompt, and all of these have the token 129264.

`Done` to `Look` means that all ranks have the rows. `Full` means that some rank has no memory for them. All ranks ask
each other before they start, so all of them say `Full`, or none, and then the number is still free. A picture takes
10,240 bytes for each of its rows, on each rank. While the image model runs, nothing else does.

### From a request to its pictures

A request with images goes through these steps on rank 0, and all others go on meanwhile:

1. `intake` takes the images out of the request and makes a draft of the prompt.
2. `looks` plans each image from the first bytes of its file: its size, its patches and its rows. If a file can't be an
   image, or if the rows are more than 26,214, the client hears it now. The prompt is finished with these sizes. All of
   this is the work of one errand (`errands`), on its own thread. Nobody has read any pixels.
3. `door` shows the request to the engine (`Drive::sight`). It says which pictures lack their pixels. Those that the
   ranks still have need none, and neither do those that are in the part of the prompt that needn't run again. In a long
   conversation these are most of them. If all others are busy, nobody knows yet which part that is, and then every
   picture that the ranks don't have needs its pixels.
4. `looks` gives the files of these pictures to `pictures`, one at a time, in the order of the requests. The same file
   twice in one request is read once. When all are read, the request goes to the engine again, and `Drive::enter` takes
   it. It refuses a prompt whose rows for images aren't exactly those of its pictures.
5. Before the first chunk that shows a picture, `drive` sends `Look`, unless the ranks still have that picture from
   another request, and `Place`. If there is no room for the picture, or `stage` or `shown` wouldn't take the order,
   this request ends and the others go on (`Album::next`). A picture that a waiting request counts on is never sent away
   for another one.

It is proved for steps 2 and 4 that every request gets the pictures of its own files, all of them, in the order in which
it shows them, whoever else comes, leaves or waits meanwhile (`looks/specs/Queue.antt`), and that patches only go to a
picture with the same file (`door/specs/Cases.antt`). Each picture begins at the first row of an image after the picture
before it (`looks/specs/Places.antt`). Every byte of a file goes to `pictures` once and in order, and an answer counts
only for the file that was sent last (`looks/specs/Turns.antt`). A picture is told apart by the SHA-256 of its file
there, and that is also how `drive` finds one that the ranks still have. For step 5, the number of a `Look` is free, and
`drive` keeps it with the key of the very picture whose patches the order has (`Remembers` in
`drive/specs/Pictures.antt`). The memory has a proof too: a request that `Looks::enter` takes leaves the patches of all
within 256 MiB, and one that has room by `Drive::sight` leaves the rows of all within 26,214 when `Drive::enter` has
taken it.

A request can be refused because of its pictures. The contracts of `looks::plan`, `looks::room` and `drive::sight` say
exactly when, and with which words:

| What is wrong | Reply |
| :--- | :--- |
| A file isn't a PNG or JPEG, is empty, has more than 18 MiB, more than 16,384 pixels on a side or 32,000,000 in all. Or the request has more than 128 images, or more than 26,214 rows of them | 400 |
| The pixels of a file are broken. Only those that are read are looked at | 400 |
| The patches of the pictures that it lacks need more than 256 MiB, and it could have a slot now | 400. It can never fit, and the client is told how much it is |
| The same, but no slot is free | 503, or 529 for `/v1/messages`. With a slot it may lack fewer of them |
| Its patches don't fit beside those of all other requests (256 MiB) | 503 or 529 |
| The files that wait need more than what is free above the floor, at least 256 MiB and at most 1 GiB | 503 or 529 |
| Its rows don't fit beside those of all other requests (26,214, which are 256 MiB on each rank) | 503 or 529 |
| `pictures` has ended, and a file has to be read | 503 or 529 |
| While it waited for its slot, a picture went that it counted on. Or the ranks have no memory for one | 503 or 529. A stream has its header by then, so an event says it |

Rank 0 runs the image model in four parts, and tells the others after each of them that it is still there. The ranks
wait only some seconds for each other. Then each rank gets a quarter of the rows from rank 0 (`Ring::swap`), and all
quarters go to all (`Ring::gather_from`), so that no cable carries more than its share.

A place holds until all of its rows have run through all layers. Then the mover forgets it. A chunk that begins or ends
within a picture takes the rows that it has, so a place needs no first row and no count. A pass that shows a picture has
one part only, as in ds41-fast.

| Limit | Value | Who looks |
| :--- | :--- | :--- |
| Rows and columns of patches | 1 to 3072 each | both |
| Rows of the prompt for a picture | up to 1024 | both |
| Places of a slot that haven't run | 128, with up to 26,214 rows, as many as a prompt may have | both |
| All pictures together | 256 MiB (`images::MOST_HELD`) | only the engine |

These are refused, and a refused order ends the mover:

| Order | When |
| :--- | :--- |
| `Look` | The number has a picture. Its sides are past a limit. The list has another length than they say, or a number that is infinite or none |
| `Place` | There is no such picture. The slot has a place that ends after the position. All of the picture's rows are before the slot's length, or its last one is past the longest text. The slot would have too many places or rows. It has open drafts or branches, or a chunk that has stopped |
| `Discard` | A number has no picture, or is there twice, or the list is empty. A slot still has a place with that picture |
| `Run` | A row that a place covers has another token than 129264. The pass is for slots that write, and one has a place, or the first word has the bit 2. It has that bit, and a place covers one of the rows. It has several parts, and a place covers a row |

What the orders about slots do with places:

| Order | The places of its slot |
| :--- | :--- |
| `Reset`, `Restore`, `Cut` | They are forgotten. So `Place` comes after these, and before the first pass that has the rows |
| `Replay` | They stay. It only moves the slot's length, and comes right after `Reset` |
| `Keep` | They stay, and the checkpoint doesn't have them |
| `Fork`, `Draft` | The slot may have none, or the order is refused. The whole prompt has run by then, so there is nothing to copy for a branch |

A row with the token 129264 that no place covers is text: it gets what the table of tokens has for it, and the Engram takes
it for the edge of an image. ds41-fast does the same, unless it runs with `--no-vision`: then the Engram takes it for a
token like any other, and this row and the next three look up other rows than here. So the engine has to place each picture
that a chunk needs, since the mover can't notice if it doesn't.

The first word of `Run` has two bits now. 1 stays what it was: the kernels for many rows. 2 says that the pass runs as if a
picture were in it. The engine sets that where ds41-fast does (`chunk_vision_class` in
`include/ds41_prefix_image.hpp`): the request reuses a prefix, the chunk has more than 1024 rows and none of a picture,
and some picture of the prompt is in the same stretch of positions. A stretch is as long as the longest chunk, and the
first one begins at 0. The kernels are then those that computed these rows the first time. The rest of a chunk that has
stopped runs as its first layers did, whatever this bit says then.

ds41-fast keeps the rows of recent pictures in the memory of rank 0's host. The mover needs nothing for that: the engine
sends `Discard` later, and gives the same number to `Place` again.

## Which tokens may come

Two things can keep a token from coming. `response_format` of a chat and `text.format` of a response can ask for an answer that
is JSON, or that follows a JSON schema. In ds41-fast that needs `DS41_JSON_SCHEMA=1`. Here it is always so. And with a
temperature, `top_p`, `top_k` and `min_p` let only the likeliest tokens come.

A pass knows nothing of either. Its rows draw among all tokens. The noise of a token depends on the seed, the position and the
token alone, so a token that may come is also the one that the row would give if only such tokens could come. `redraw` looks
at the tokens of these requests before anybody gets them, and the mover says more about those that may not stay:

1. `intake` reads the schema with `schema`, which makes a grammar of it, or refuses the request. The prompt says at the end
   of its first message which schema it is (`ask::with_form`). Stop texts can't be combined with it, nor a tool that has
   to be called.
2. If the prompt begins the thinking, the answer begins after `</think>`. Until then every token may come but the one
   that ends the text.
3. `forms` keeps the grammar of each such request, and where its answer is. A draft that may not come isn't sent at all, nor
   one that ends the text.
4. `sieve::take` says which filter a request has. Without a temperature it has none, and a `top_k` of 1 is the same as no
   temperature.
5. When all passes of a turn have run, `drive/src/again.rt` finds the rows of these requests. For all other requests nothing is
   looked at, and no order goes out.
6. If the grammar refuses a token, `Redraw` asks for the row's best one among those that may come. If the request has a filter,
   `Weigh` asks how much stands ahead of the token, and of the best one that is kept, and `sieve::pick` chooses.
7. A row after a draft only counts if the row before it gave that draft. So this goes in rounds, until each row that counts has
   its token. Only then the turn ends.
8. What comes back goes through the grammar again before the client gets it. The answer ends when nothing more may come,
   or with the token that ends the text where the text is whole.
9. If no token can come any more, the request ends with the error `grammar_fault`. That takes a vocabulary without some
   byte, since a grammar only goes where a right text goes on.

The first token of a request whose whole prompt was in a checkpoint goes the same way after `Choose`.

| Kind | Order | Words | Answer |
| :--- | :--- | :--- | :--- |
| 50 | `Redraw` | (row or none, slot, position, sample)*, word* | `Tokens` |
| 51 | `Weigh` | (row or none, slot, position, sample, the token that it gave, `top_p`, `top_k`, `min_p`)*, word* | `Weighed` |

There are up to eight rows, and 4,040 words for each, or none in a `Weigh` without masks. Token `n` may come if bit `n % 32` of
word `n / 32` is 1. A row without a number is the last one of its slot.

This is proved:

- Each row that counts ends with the token that it should have (`right` in `redraw/specs`), if the mover's answers are true to
  the row: a `Redraw` gives the best token of the mask, and `Weigh` says of the row what `Tells` in `sieve/specs/Lib.antt` says.
  Then `pick` gives the token that the definition of the filters names (`picks` in `sieve/lemmas/Picks.antt`). The definition
  speaks of the row's logits, but how likely a token is, the mover computes with floats. That is tested.
- Whatever the mover says, no token that a grammar refuses gets through (`fine`), and each round settles a row, so there is an end
  (`less`).
- The client gets the beginning of a right text whatever the GPUs give, and all of one if the answer ends as a whole one (`right`
  of `Forms::heard`).
- What a request asked for stays with it from the list of those that wait to its slot, so its rows draw with its own seed and
  temperature, and its own filter is asked (`Same_asks` in `drive/specs/Asks.antt`). If a checkpoint has the whole prompt, the
  first token is drawn from the prompt's last row with the same (`First_draws`).
- A request without a schema and without a filter gets what the passes gave (`given_after` in `drive/specs/Again.antt`).

## The memory of the pages

The pool only gives out pages that have memory. It begins with none, `add_slab` gives it the pages of one more slab after
a `Map`, and `take_slab` takes them back before an `Unmap`, if none of them is in use. So no pass can ever name a page
without memory, and a refused `Map` leaves no request behind with pages that it can't use.

`slabs` says when. If a request that waits needs more pages than there are, a `Map` comes before it is admitted. When any
rank refuses that, parked slots go, the oldest first. If that isn't enough, the request waits for those that run, and if
nobody runs, it is refused. Its client is told that it may work in a minute, as in the original.

A rank also refuses if its memory comes too slowly. That happens if Linux has enough, but in small pieces, and has to move
these about to make pages of 2 MiB. One such `Map` could take a minute, and every request waits for it. So each mover gives up
after five seconds (`PATIENCE` in `mover/src/pages.rs`), and keeps what it had got for the next try. Refused tries may take
two seconds together. After that only the slabs that are needed are tried, and not a few more to spare. If that is refused
too, no slab gets memory for 30 seconds, and the requests go on with the pages that there are. (`Spent` in
`slabs/src/lib.rt`.)

Slabs without a page in use are given back when nothing runs, or when any rank has little memory left. `drive` looks for those at most twice a second. While requests run, it takes some only once between two turns, since a
request that waits would ask for them again, and nobody would get a token for as long as that goes on.

A copy of a page waits for the next pass, and by then nobody may use the page that it reads: the slot that had it may
have been reset. The page may even belong to another request already, or be where one of its own copies goes. That
does no harm. Only a pass writes to pages, every pass makes all copies before anything else, and it makes them in the
order in which they came to be owed. `lead/specs/Owed.antt` says what that comes to: once the copies are made, each
slot has what `serve` counts on. `Others::copy` keeps that promise when a request adds its own.

One thing would break it: a slab that loses its memory while a copy has yet to read a page of it, or to write one. The
mover refuses to copy a page without memory. But if the slab got memory again before the pass, nobody would notice,
and the request would go on from pages with anything in them. So `shrink` leaves such slabs alone (`Others::owes`),
and its contract says that every slot still gets what it must, whatever the pages of the slabs that it takes hold
afterwards. A copy also runs if its request was cancelled meanwhile: a later copy may read what it writes.

`lose_a_page` in `tests/drive_check.cpp` plays this by hand, and an engine whose `shrink` takes such slabs fails there.
Random schedules don't come by it: 600 of them didn't, though some were made to prefer it.

So the pages of a copy that waits have memory from the moment when it is owed until it is made. The pool gives out no page
without it (`have_memory` of `Slots::fork`), `shrink` never takes it, and nothing else takes any. `Follows` in
`drive/specs/Follows.antt` says so, and it holds for the driver after every event.

That is about the pool's note of which slabs have memory. `stage` has a note of its own, since it follows the orders. The two
differ while an order for memory waits, or while a `Map` has no answer, and then only by the slabs of that one order. `Slabs_so`
in `drive/specs/Memory.antt` says so, and it is a part of `Drive` too (`ghost memory`). At most one such order waits at a time. A
`Map` names only slabs without memory, an `Unmap` only slabs that have some, and both name each slab once. So `stage` takes
every order for memory, and also gives back the slabs of a `Map` that some rank has refused.

That each page of a pass has memory is proved from this, and nobody looks at the pages again before a `Run` goes out.
`tests/drive_check.cpp` has a mover that does, and that refuses a copy from a slab that lost its memory since the last pass, also
if it has some again.

## The HTTP side

`desk` has the connections. For each one it holds how far its request is read (`http`), the request (`ask`), and while it
runs, the decoder of its tokens (`tokens`), the finder of calls (`calls`), the stop sequences (`stops`), the format of its
answer (`answers`), and the bytes that the socket hasn't taken yet. `door` makes the calls to the sockets.

- Sockets never block. A connection that doesn't take its bytes for too long is closed, and its request cancelled. How much
  may wait for one is limited.
- A connection that closes cancels its request. So does the end of its time.
- `pace` holds tokens back while a long prompt runs, and tells `drive` how long the streams can wait.
- Reading a request, building its grammar and its tokens takes long for a large one. `door` gives that to `errands`, which has
  threads for it, and goes on with all others. More on that is below.
- When the engine is gone, whoever waits for it gets an error, also if its request is still being read. The sockets have half a
  second to take what is left.
- A request with the method HEAD gets the head of its reply and no body, also if it is refused, comes too late or finds no
  place. An address below `/v1` that doesn't exist gives an error in JSON. All else that doesn't exist gives a plain 404.

Its contract: each connection gets exactly the bytes that `answers` gives for the tokens of its own request, in order, and
at most one answer for each request that it sent.

## Requests on threads of their own

Reading a large request takes long: its JSON, its grammar, and most of all the tokens of its prompt
([port.md](port.md), "What a request costs to read"). `errands` does that on threads, so rank 0 is back at its sockets and
pipes meanwhile. It is the only part of the engine with threads. The other ranks have none.

- **Three lines.** One is for bodies of up to 256 KiB, one for up to 4 MiB, and one for larger ones. Six errands run at once
  in the first, two in the second and one in the third. So a huge request only holds up other huge ones. 256 KiB are about
  60,000 tokens of English, and 4 MiB about a million, which is all that the model takes. What is larger has pictures, or is
  refused in the end. In each line the first to come is the first to begin.
- **Two kinds of errands.** `Read` turns the bytes of a request into a `Task`. If that goes on from a stored response, or has
  pictures, rank 0 adds the stored items or waits for the sizes of the pictures. Then `Settle` makes the tokens of the prompt.
- **Threads make no system calls.** The claim of `engine` is about each call that it makes, and Rattle can't say in a
  closure's contract which ones a thread may make. So a thread can't wake `ppoll`. It leaves its result in a list behind a
  lock, and rank 0 looks there: 50 µs after an errand began, and then after a quarter of the time that has gone by, but once
  in a millisecond at least. So a client waits a quarter longer at most, and never more than a millisecond.
- **What has no text**, such as `/health`, is done at once, without a thread. If Linux refuses a thread, rank 0 does the errand
  itself, and the others wait for it.
- **A client that leaves** takes its errands out of the lines. A thread that has begun goes on to its end, and `desk` drops
  what it gives.
- **What is proved.** Each result is what `does` gives for an errand of the same connection, with this engine's vocabulary and
  rules. `door` puts the connection's number into the errand when it makes it, and a result can only be made with the number
  of its errand. It says so of itself, and keeps that on its way from one thread to the other. `desk` can't tell a `Task` of a thread from one that it made,
  so all that it promises holds as before. No line has more threads than it may, and the lines keep their order.
- **What isn't proved:** that the errand of a result is one that `door` gave. No line of `errands` makes one or changes its
  number, but no contract says so. The tests of the whole engine check it. Nor is it proved that each errand gets a result, that
  a thread ends, or how long it takes.
- **Memory.** All threads take it from the engine's own. "What a request costs to read" says how much that can be. There is one
  huge body at a time, as when rank 0 read them all itself.

## Programs

- `engine` on all ranks: `ranks::start` until they have met, and `ranks::ring` after the first order, which is `Load`.
- `engine` on rank 0: `door`, `drive`, `ranks::guide`, and the loop around `ppoll` (`engine/src/lead.rt`). While an order
  runs, it serves the clients. When the answer comes, the next order goes out before the tokens do. Only a request's first
  token goes out before it, since the drafts then learn the whole prompt, and that takes longer the longer it is. It opens
  its port once the weights are there, the movers are connected and the kernels have run once. When its standard input
  ends, the clients have 5 s to get the rest of their answers. Whoever has none then gets an error, and half a second to take
  it. Then it says `Stop` to all ranks.
- `engine` on ranks 1 to 3: `links`, and the loop of `ranks::follow`. An order is checked with `orders::order_of`, passed on,
  and its answer sent back.
- `launch/start.sh` checks the four nodes, starts a mover and an engine on each, and waits until rank 0 answers. On each node
  a process stays with the two: when one ends, so does the other, and both end when too little memory is free.
  `launch/stop.sh` tells that process on each node to stop. It holds the other end of the engine's standard input. So rank 0
  stops too if that process is killed. If the engine ends while requests are open, each gets an error, whatever the reason
  is (`Door::breaks`). The engine takes no signals: the ARM64 backend of Rattle doesn't have their calls.

Its settings are arguments, `--name value`, and `settings` reads them. Each has to be there, once: only the launcher has
defaults. It gives all ranks the same but for `--rank`, and the ranks compare what they have to share when they meet
(`links::agree`). ds41-fast reads more than 500 environment variables, and ignores one whose
name is mistyped.
