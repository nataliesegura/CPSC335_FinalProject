"""
core.py - THE ALGORITHM ENGINE  (CPSC 335 Final Project)

This is the file you complete. Every project option (GridRestore, ShipSmart,
BloodLink) uses these SAME functions, so the app works as soon as they do.

    Part 1  build_index                      hash table + duplicate check
    Part 2  merge_sort, lower_bound          divide & conquer sort, binary search
    Part 3  MinHeap                          priority queue
    Part 4  greedy_select                    greedy algorithm
    Part 5  dp_select                        dynamic programming (0/1 knapsack)
    Part 6  bfs_reachable, dijkstra, mst_kruskal   graph algorithms
    Part 7  kmp_search                       string matching
    Part 8  tour_brute_force, tour_heuristic an NP-hard problem (TSP)

RULES (checked by check_project.py):
  * Write the algorithms yourself. Inside this file do NOT use:
    sorted(), .sort(), heapq, bisect, str.find(), str.index(), str.count(), re.
  * dict, set, list, collections.deque and itertools.permutations ARE allowed.
  * Do not change any function name or its inputs/outputs. The app and the
    tests depend on them.

Delete each `raise NotImplementedError(...)` line when you write that function.
Run  python check_project.py  to see which parts pass.
"""

from collections import deque
from itertools import permutations
import time


# =====================================================================
# PART 1 - Hash table lookup                              (Weeks 2, 11)
# =====================================================================
def build_index(records, key):
    """Index records by record[key] and find duplicate keys.

    records : list of dicts, e.g. [{"id": "A", ...}, {"id": "B", ...}]
    key     : the field to index by, e.g. "id"

    Return (index, duplicates)
      index      : dict  key value -> record   (keep the FIRST record seen)
      duplicates : list of key values seen more than once, in the order found

    Example: records with ids A, B, A  ->  ({"A": ..., "B": ...}, ["A"])
    Target: expected O(n) time.
    """
    index = {}
    duplicates = []

    for record in records:
        k = record[key]
        if k not in index:
            index[k] = record
        else:
            duplicates.append(k)

    return index, duplicates


# =====================================================================
# PART 2 - Merge sort and binary search                        (Week 4)
# =====================================================================
def merge_sort(items, key=lambda x: x):
    """Return a NEW list with the items sorted by key(item), smallest first.

    Must be STABLE: items with equal keys keep their original order.
    Steps: 1) a list of 0 or 1 items is already sorted 
           2) split in half and merge_sort each half (recursion)
           3) merge the two sorted halves: repeatedly take the smaller front item
              (when the keys are equal, take from the LEFT half -> stable)
    Target: O(n log n).
    """
    
    # step 1:
    if len(items) <= 1:
        return list(items)

    # step 2:
    middle = len(items) // 2
    leftHalf = merge_sort(items[:middle], key)
    rightHalf = merge_sort(items[middle:], key)

    # step 3:
    mergedList = []
    x = 0 # the left pointer
    y = 0 # the right pointer

    while x < len(leftHalf) and y < len(rightHalf):
        if key(leftHalf[x]) <= key(rightHalf[y]): # guarantees when the keys are equal, its take from the left half
            mergedList.append(leftHalf[x])
            x += 1
        else:
            mergedList.append(rightHalf[y])
            y += 1

    # makes sure that if one of the halves is longer than the other, it will add the rest of the items to the merged list
    while x < len(leftHalf):
        mergedList.append(leftHalf[x])
        x += 1

    while y < len(rightHalf):
        mergedList.append(rightHalf[y])
        y += 1

    return mergedList


def lower_bound(sorted_items, target, key=lambda x: x):
    """Binary search on a list already sorted by key.

    Return the FIRST index i where key(sorted_items[i]) >= target.
    If every item is smaller than target, return len(sorted_items).

    Example: [1, 3, 3, 5, 9] with target 3 -> 1,  target 4 -> 3,  target 10 -> 5
    Target: O(log n).  Keep two pointers lo, hi and halve the range each step.
    """
    lo = 0
    hi = len(sorted_items) # the upper bound for the binary search

    while lo < hi:
        middle = (lo + hi) // 2
        if key(sorted_items[middle]) < target: # if this is true then that means the first index is in the RIGHT half
            lo = middle + 1 # so move the lower bound to the right of the middle index since we know that the first index is not in the left half
        else:
            hi = middle # because we know it wouldn't be in the right half

    return lo


# =====================================================================
# PART 3 - Priority queue (binary min-heap)                    (Week 11)
# =====================================================================
class MinHeap:
    """A binary min-heap of (priority, item) pairs stored in a Python list.

    The SMALLEST priority comes out first. Priorities may be numbers or tuples.
    When two priorities are equal, the item pushed FIRST comes out first.
    Hint: store entries as (priority, counter, item) and compare (priority, counter).

    For index i: parent = (i - 1) // 2, children = 2*i + 1 and 2*i + 2.
    """

    def __init__(self):
        self._a = []          # the heap array
        self._count = 0       # insertion counter for tie-breaking

    def __len__(self):
        return len(self._a)

    def push(self, priority, item):
        """Add an item. Append at the end, then 'bubble up'. O(log n)."""
        newEntry = (priority, self._count, item)
        self._count += 1
        self._a.append(newEntry) # appending at the end keeps tree shape complete without needing to shift any other items

        # bubble up so that the new item isn't smaller than its parent
        newEntryIndx = len(self._a) - 1
        while newEntryIndx > 0: # more than 1 item in the heap
            parent = (newEntryIndx - 1) // 2
            if self._a[newEntryIndx][:2] < self._a[parent][:2]: # just comparing the priority and counter, not the item itself to avoid weird comparisons
                self._a[newEntryIndx], self._a[parent] = self._a[parent], self._a[newEntryIndx] # if true, swap places
                newEntryIndx = parent
            else: # all positions are good
                break

    def peek(self):
        """Return (priority, item) with the smallest priority without removing it.
        Raise IndexError if the heap is empty. O(1)."""
        if not self._a:
            raise IndexError("heap is empty")
        
        priority, _count, item = self._a[0] # index 0 is the smallest priority
        return (priority, item)

    def pop(self):
        """Remove and return (priority, item) with the smallest priority.
        Move the last entry to the top, then 'bubble down'.
        Raise IndexError if the heap is empty. O(log n)."""
        if not self._a:
            raise IndexError("heap is empty")

        poppedPriority, _poppedCount, poppedItem = self._a[0] # recording them to return later
        last = self._a.pop()

        if self._a:
            self._a[0] = last # removes entry with smallest priority and replaces it with the last entry
            indx = 0
            heapSize = len(self._a)
            
            # now we need to bubble down so everything is correctly ordered again
            while True:
                leftChild = 2 * indx + 1
                rightChild = 2 * indx + 2
                smallest = indx # assumes the current index is the smallest
                
                # if _Child exists AND its priority is lower than parent:
                if leftChild < heapSize and self._a[leftChild][:2] < self._a[smallest][:2]:
                    smallest = leftChild
                if rightChild < heapSize and self._a[rightChild][:2] < self._a[smallest][:2]:
                    smallest = rightChild

                # if lowest priority isn't the parent, swap
                if smallest != indx:
                    self._a[indx], self._a[smallest] = self._a[smallest], self._a[indx]
                    indx = smallest
                else: # order is correct
                    break

        return (poppedPriority, poppedItem)


# =====================================================================
# PART 4 - Greedy                                               (Week 5)
# =====================================================================
def greedy_select(items, capacity):
    """Greedy choice: best value per unit of weight first.

    items    : list of dicts {"id": ..., "weight": positive int, "value": number}
    capacity : int, the most total weight you may take

    1) order the items by value / weight, highest first (use YOUR merge_sort;
       equal ratios keep their original order)
    2) walk that order and take every item that still fits

    Return (chosen_ids, total_value, total_weight), chosen_ids in the order taken.
    Target: O(n log n).
    """
    # step 1: highest ratio first. Negating the key turns merge_sort's smallest-first
    # into highest-first while staying stable (reversing the list would flip ties).
    byRatio = merge_sort(items, key=lambda item: -item["value"] / item["weight"])

    # step 2: take every item that still fits (skip ones that don't, keep looking)
    chosenIds = []
    totalValue = 0
    totalWeight = 0
    for item in byRatio:
        if totalWeight + item["weight"] <= capacity:
            chosenIds.append(item["id"])
            totalValue += item["value"]
            totalWeight += item["weight"]

    return chosenIds, totalValue, totalWeight


# =====================================================================
# PART 5 - Dynamic programming: 0/1 knapsack                (Weeks 6-7)
# =====================================================================
def dp_select(items, capacity):
    """Same input and output as greedy_select, but always the BEST total value.

    Table: best[i][c] = best value using only the first i items with capacity c
      best[0][c] = 0
      best[i][c] = best[i-1][c]                                  (skip item i)
                   or best[i-1][c - w] + v   if w <= c           (take item i)
    Then walk back from best[n][capacity] to find which items were taken.

    Return (chosen_ids, total_value, total_weight). chosen_ids in the same order
    as the items list. Target: O(n * capacity) time.
    """
    n = len(items)

    # best[i][c]; row 0 is all zeros (no items -> no value)
    best = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        weight = items[i - 1]["weight"] # row i is about item i-1 in the list
        value = items[i - 1]["value"]
        for c in range(capacity + 1):
            best[i][c] = best[i - 1][c] # skip item i
            if weight <= c and best[i - 1][c - weight] + value > best[i][c]:
                best[i][c] = best[i - 1][c - weight] + value # taking item i is strictly better

    # walk back: if the value changed from the row above, item i-1 was taken
    chosenIds = []
    totalWeight = 0
    c = capacity
    for i in range(n, 0, -1):
        if best[i][c] != best[i - 1][c]:
            chosenIds.append(items[i - 1]["id"])
            totalWeight += items[i - 1]["weight"]
            c -= items[i - 1]["weight"]

    chosenIds.reverse() # the walk went backwards, so flip back to the items-list order
    return chosenIds, best[n][capacity], totalWeight


# =====================================================================
# PART 6 - Graphs                                           (Weeks 9-10)
# graph format: dict  node -> list of (neighbor, weight), undirected
# =====================================================================
def bfs_reachable(graph, start, blocked_edge=None):
    """Breadth-first search from start.

    blocked_edge : None, or a pair (u, v) that may NOT be used in either
                   direction (for example a broken line or a closed road).

    Return a dict  node -> number of hops from start  for every reachable node
    (start itself has 0). Use collections.deque as the queue. Target: O(V + E).
    """
    blockA, blockB = blocked_edge if blocked_edge is not None else (None, None)

    hops = {start: 0} # also works as the "visited" set
    queue = deque([start])

    while queue:
        node = queue.popleft() # O(1), unlike list.pop(0)
        for neighbor, _weight in graph[node]:
            if (node == blockA and neighbor == blockB) or (node == blockB and neighbor == blockA):
                continue # the broken link can't be used in either direction
            if neighbor not in hops: # record hops when first discovered so no node is queued twice
                hops[neighbor] = hops[node] + 1
                queue.append(neighbor)

    return hops


def dijkstra(graph, start):
    """Shortest paths from start (all weights >= 0). Use YOUR MinHeap.

    Return (dist, prev)
      dist[node] : length of the shortest path from start
      prev[node] : the node just before it on that path (prev[start] = None)
    Only reachable nodes appear in dist and prev. Target: O((V + E) log V).
    """
    dist = {start: 0}
    prev = {start: None}
    heap = MinHeap()
    heap.push(0, start)

    while len(heap):
        d, node = heap.pop()
        if d > dist[node]:
            continue # stale entry: a shorter path to this node was already found

        for neighbor, weight in graph[node]:
            newDist = d + weight
            if neighbor not in dist or newDist < dist[neighbor]: # found a shorter path
                dist[neighbor] = newDist
                prev[neighbor] = node
                heap.push(newDist, neighbor) # old, longer entries stay in the heap and get skipped above

    return dist, prev


def path_to(prev, target):
    """GIVEN (do not change). Rebuild the path start -> target from prev."""
    if target not in prev:
        return []
    path = []
    while target is not None:
        path.append(target)
        target = prev[target]
    path.reverse()
    return path


def mst_kruskal(nodes, edges):
    """Minimum spanning tree with Kruskal's algorithm + union-find.

    nodes : list of node ids
    edges : list of (u, v, cost)

    Sort the edges by cost (YOUR merge_sort), then add each edge whose ends are
    in different components. Return (tree_edges, total_cost), tree_edges as
    (u, v, cost) in the order added. Target: O(E log E).
    """
    # union-find: every node starts as its own component
    parent = {node: node for node in nodes}

    def find(x):
        """Return the root of x's component (path halving keeps the trees short)."""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    treeEdges = []
    totalCost = 0

    for u, v, cost in merge_sort(edges, key=lambda edge: edge[2]): # cheapest first, ties keep input order
        rootU = find(u)
        rootV = find(v)
        if rootU != rootV: # different components, so this edge can't make a cycle
            parent[rootU] = rootV # union
            treeEdges.append((u, v, cost))
            totalCost += cost

    return treeEdges, totalCost


# =====================================================================
# PART 7 - String matching                                     (Week 12)
# =====================================================================
def kmp_search(text, pattern):
    """Knuth-Morris-Pratt. Return a list of EVERY start index where pattern
    occurs in text, overlapping matches included. Empty pattern -> [].

    Example: kmp_search("aaaa", "aa") -> [0, 1, 2]
    1) build the failure table: fail[i] = length of the longest proper prefix of
       pattern[:i+1] that is also a suffix of it
    2) scan the text once, never moving backwards in the text
    Target: O(n + m).  Do not use str.find, str.index, `in` on strings, or re.
    """
    txtLen = len(text)
    patLen = len(pattern)

    if txtLen == 0 or patLen == 0 or patLen > txtLen:
        return []
    
    # step 1: build the failure table
    
    fail = [0] * patLen
    length = 0 # to track how many letters at the front match / indexing next front letter you'll check
    indx = 1 # starts at 1 because the letter at [0] has no smaller prefix
             # marks the end of the chunk you're looking at
    
    while indx < patLen:
        if pattern[indx] == pattern[length]:
            length += 1
            fail[indx] = length
            indx += 1
        elif length > 0:
            length = fail[length - 1]
        else: # if length == 0
            fail[indx] = 0
            indx += 1
            
    # step 2: scan text (once, and never moving backwards in the text)
    
    # pointers:
    t = 0 # for text
    p = 0 # for pattern
    
    matches = []
    
    while t < txtLen:
        if text[t] == pattern[p]:
            t += 1
            p += 1
            if p == patLen: # found a pattern match
                matches.append(t - patLen) # subtract so it gives the starting index of the match
                p = fail[p - 1] # to catch overlapping matches
        elif p > 0:
            p = fail[p - 1] # mismatch so the failure table moves the pattern pointer back to the next best prefix
        else: # if p == 0
            t += 1 # advance to next letter in the text

    return matches


# =====================================================================
# PART 8 - An NP-hard problem: the shortest tour (TSP)          (Week 14)
# dist format: dist[a][b] = travel cost from place a to place b
# =====================================================================
def tour_cost(order, dist):
    """GIVEN (do not change). Cost of order[0] -> ... -> order[-1] -> order[0]."""
    return sum(dist[order[i]][order[(i + 1) % len(order)]] for i in range(len(order)))


def tour_brute_force(start, stops, dist):
    """EXACT answer: try every order of the stops (itertools.permutations).

    Each tour begins at start, visits every stop once, and returns to start.
    Return (order, cost) where order is a list beginning with start
    (do not repeat start at the end). If stops is empty return ([start], 0).
    Target: O(n!) - only for about 9 stops or fewer.
    """
    if not stops:
        return [start], 0

    bestCost = float("inf") # set to infinity so that any new cost will be less than it
    bestOrder = []

    for perm in permutations(stops): # goes through every possible rearrangement (perm) of the stops given
        order = [start, *perm] # create the order of the tour starting with start and then adding the permutation of stops
        cost = 0 # reset the cost for each permutation
        
        for indx in range(len(order) - 1): # loops through each stop in the current order
            currentStop = order[indx]
            nextStop = order[indx + 1]
            cost += dist[currentStop][nextStop] # distance from currentStop to nextStop
        
        cost += dist[order[-1]][start] # finish with adding the cost of going from last stop back home

        if cost < bestCost: # compare to current best cost, replace if better
            bestCost = cost
            bestOrder = order

    return (bestOrder, bestCost)


def tour_heuristic(start, stops, dist):
    """FAST answer: nearest neighbor, then 2-opt improvement.

    1) nearest neighbor: from start, always go to the closest unvisited stop
    2) 2-opt: try reversing every segment order[i..j] (i >= 1, so start stays
       first); keep a reversal if it makes the tour shorter; repeat until no
       reversal helps
    Return (order, cost) in the same format as tour_brute_force.
    """
    if not stops:
        return [start], 0

    # step 1: nearest neighbor. A list (not a set) keeps tie-breaking the same on every run.
    order = [start]
    unvisited = list(stops)
    current = start
    while unvisited:
        nearest = min(unvisited, key=lambda stop: dist[current][stop])
        order.append(nearest)
        unvisited.remove(nearest)
        current = nearest

    # step 2: 2-opt. i starts at 1 so start stays first; keep any reversal that shortens the tour.
    bestCost = tour_cost(order, dist)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(order) - 1):
            for j in range(i + 1, len(order)):
                candidate = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                candidateCost = tour_cost(candidate, dist)
                if candidateCost < bestCost: # strictly shorter, so the loop must end
                    order = candidate
                    bestCost = candidateCost
                    improved = True

    return order, bestCost


# =====================================================================
# GIVEN - timing helper for the speed report               (Weeks 3, 13)
# =====================================================================
def time_it(func, *args, repeat=3):
    """GIVEN (do not change). Best wall-clock time in seconds over `repeat` runs."""
    best = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        func(*args)
        t = time.perf_counter() - t0
        best = t if best is None or t < best else best
    return best
