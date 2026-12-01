#1D DP O(n)->O(1) space! Two options at each step
def rob(nums):
    if not nums:
        return 0
    if len(nums) == 1:
        return nums[0]

    n = len(nums)
    dp = [0] * n
    dp[0] = nums[0]
    dp[1] = max(nums[0], nums[1])

    for i in range(2, n):
        dp[i] = max(dp[i-1], dp[i-2] + nums[i])

    return dp[-1]

def rob(nums):
    if not nums:
        return 0
    if len(nums) == 1:
        return nums[0]

    prev1 = nums[0]
    prev2 = max(nums[0], nums[1])

    for i in range(2, len(nums)):
        curr = max(prev2, prev1 + nums[i])
        prev1 = prev2
        prev2 = curr

    return prev2

# Dynamic programming (DP) isn’t defined by “using a hash map or array.”
# It’s defined by breaking a problem into overlapping subproblems and combining their optimal solutions.
# DP + DFS + Tree

class Solution:
    def rob(self, root: Optional[TreeNode]) -> int:
        def dfs(node):
            if node == None:
                return (0,0) # rob, not rob
            robleft, notrobleft = dfs(node.left)
            robright, notrobright = dfs(node.right)

            rob = node.val + notrobleft + notrobright
            notrob = max(robleft, notrobleft) + max(robright, notrobright)
            return (rob, notrob)
        return max(dfs(root))

# O(n) -> O(1) DP
class Solution:
    # def numWays(self, n: int, k: int) -> int:
    #     dp = [[1] * k for i in range(n)]
    #     if n>1:
    #         dp[1] = [k] * k # the number of ways where last fence color is j 
    #         for i in range(2, n):
    #             for j in range(k):
    #                 dp[i][j] = sum([dp[i-1][a] for a in range(k) if a!=j])
    #                 dp[i][j] += sum([dp[i-2][a] for a in range(k) if a!=j])
    #     return sum(dp[-1]) 

    def numWays(self, n: int, k: int) -> int:
        if n == 0:
            return 0
        if n == 1:
            return k
        
        # Initialize for n=2
        same = k  # Ways where last two posts are same
        diff = k * (k - 1)  # Ways where last two posts are different
        
        # Iterate from 3rd post to nth post
        for i in range(3, n + 1):
            # For same, previous must be diff, and we use same color (1 choice)
            new_same = diff
            # For diff, previous can be same or diff, and we use k-1 colors
            new_diff = (same + diff) * (k - 1)
            # Update for next iteration
            same, diff = new_same, new_diff
        
        return same + diff
        
# O(n) -> O(1) dp to store the minimum cost to paint i house where j color is used for the last house
class Solution:
    def minCost(self, costs: List[List[int]]) -> int:
        dp = costs[0]
        if len(costs)>1:
            for i in range(1,len(costs)):
                dp1 = dp[:]
                for j in range(3):
                    dp[j] = costs[i][j] + min(dp1[(j+1)%3],dp1[(j+2)%3])
        return min(dp)

# 1D DP: time O(N*sqrt(N)), space O(N), two loops to search for every single possible sqaure number
class Solution:
    def numSquares(self, n: int) -> int:
        dp = [i for i in range(n+1)]

        for i in range(1, len(dp)):
            j=1
            while j**2<=i:
                dp[i] = min(dp[i], 1+dp[i-j**2])
                j+=1
        return dp[-1]

# Bottom up 2D->1D DP: triangle problem
class Solution:
    def minimumTotal(self, triangle: List[List[int]]) -> int:
        dp = triangle[-1] #copy the last row
        for i in range(len(triangle)-2,-1,-1): #so traversal start from the second last row
            for j in range(len(triangle[-1]) - (len(triangle)-1-i)):
                dp[j]= min(dp[j],dp[j+1]) + triangle[i][j]
                
        print("start testing python range function: They both should output 0-2")
        for i in range(0, 3):
            print(i)
        for i in range(2,-1,-1):
            print(i)

        return dp[0]
    
# Binary branching, string dynamic programming: Decode Way
class Solution:
    def numDecodings(self, s: str) -> int:
        dp = [0]*(len(s)+1)
        dp[0]=1 #1 as starting point, because string will not be empty
        dp[1]= 1 if s[0]!="0" else 0 #if string start from 0, there is no way to decode
        for i in range(2, len(s)+1):
            if s[i-1]!="0": #if current char is not 0, number of additional decode ways is the same as previous char
                dp[i]+=dp[i-1]
            if s[i-2]!="0" and 1<=int(s[i-2:i])<=26: #if current double char is 10-26, number of additional ways is the same as two char ahead; 
                dp[i]+=dp[i-2]  #if current double char is 00-09, it is not a valid double char, do not add anything
        return dp[-1]
    
#2D->1D DP based on True / False        
class Solution:
    def isInterleave(self, s1: str, s2: str, s3: str) -> bool:
        n,m,s = len(s1),len(s2),len(s3)
        dp=[[False]* (m+1) for _ in range(n+1)]
        dp[0][0]=True #s1 = "", s2 = "", s3 = ""
        if n + m != s:
            return False

        for i in range(1, n+1): # s2 = ""
            if s1[i-1]==s3[i-1] and dp[i-1][0]:
                dp[i][0]= True
        for i in range(1, m+1): # s1 = ""
            if s2[i-1]==s3[i-1] and dp[0][i-1]:
                dp[0][i] = True

        for i in range(1, n+1):
            for j in range(1, m+1):
                if (s2[j-1]==s3[i+j-1] and dp[i][j-1]) or (s1[i-1]==s3[i+j-1] and dp[i-1][j]): # look at up and left, if the current s3 char is the same as the s1[i-1] or s2[j-1]
                    dp[i][j] = True
        return dp[n][m]
    
    def isInterleave1D(self, s1: str, s2: str, s3: str) -> bool:
        n, m, s = len(s1), len(s2), len(s3)
        if n + m != s:
            return False

        dp = [False] * (m + 1)
        dp[0] = True

        for j in range(1, m + 1):
            dp[j] = dp[j - 1] and s2[j - 1] == s3[j - 1]

        for i in range(1, n + 1):
            dp[0] = dp[0] and s1[i - 1] == s3[i - 1]
            for j in range(1, m + 1):
                dp[j] = (dp[j] and s1[i - 1] == s3[i + j - 1]) or (dp[j - 1] and s2[j - 1] == s3[i + j - 1])

        return dp[m]
        
class Solution: # O(n^3) -> O(n^2) 2D DP + MULTIPLE->TWO options at each step (because only the max matters)!
    def maxProfit(self, k: int, prices: List[int]) -> int:
        n = len(prices)
        dp=[[0]*n for i in range(k+1)] #max profit at jth day after at most i transactions (k max here)
        for i in range(1, k+1):
            max_diff = -prices[0] + 0 #The maximum value of dp[i-1][b] - prices[b] for all b < j
            for j in range(1, n):
                #option 1. O(n^3) 
                #dp[i][j] = dp[i][j-1]  # default: sell before day j+1 and do nothing on day j+1, take the max profit at jth day
                #for b in range(j):  # Then try all buy days before day j+1 (at most day j -> idx=j-1) and sell on day j+1 (idx=j), and add the max profit at day b-1 from i-1 transactions. However, if you buy on day 1, there is no day 0. Since the question is asking at most k transactions, it is ok to buy and sell on the same day and it will just waste one transaction if you do that, so let' go back to the max profit at day b from i-1 transactions -> dp[i-1][b]
                    #dp[i][j] = max(dp[i][j], prices[j] - prices[b] + dp[i-1][b])
                #option 2. O(n^2)
                dp[i][j]=max(dp[i][j-1], prices[j]+max_diff) 
                max_diff = max(max_diff, -prices[j]+dp[i-1][j-1])
        #print(dp)
        return dp[k][n-1]

#prices =[2,4,1]
        #[0,0,0]
        #[0,2,2]
        #[0,2,2]

# 2 1D DP array or 0D
class Solution:
    def maxProfit21D(self, prices: List[int], fee: int) -> int:
        hold = [0] * (len(prices)+1)
        hold[0] = -float("inf")
        free = [0] * (len(prices)+1)

        for i in range(1, len(prices)+1):
            hold[i] = max(hold[i-1], free[i-1]-prices[i-1])
            free[i] = max(hold[i-1]+prices[i-1]-fee, free[i-1])

        return free[-1]

    def maxProfit(self, prices: List[int], fee: int) -> int:
        n = len(prices)
        hold, free = -prices[0], 0
        
        for i in range(1, n): #not n+1
            tmp = hold
            hold = max(hold, free - prices[i])
            free = max(free, tmp + prices[i] - fee)
        
        return free

# 2 1D DP array or 1D or 0D
class Solution:
    def numTilings2(self, n: int) -> int:
        #p[n] = number of ways to tile a 2×n board with one square missing (either upper or lower tile).
        #dp[n] = number of ways to tile a 2 × n board completely.
        MOD = 10**9 + 7

        if n <= 2:
            return n

        # Base cases
        dp = [0] * (n + 1)  # full tiling counts
        p  = [0] * (n + 1)  # partial tiling counts (one square missing)

        dp[1] = 1  # only one vertical domino fits
        dp[2] = 2  # two verticals or two horizontals
        p[2] = 1   # single column with one cell missing (top or bottom)

        # Fill using the recurrences:
        # dp[i] = dp[i-1] + dp[i-2] + 2*p[i-1]
        # p[i]  = p[i-1] + dp[i-2]
        for i in range(3, n + 1):
            dp[i] = (dp[i-1] + dp[i-2] + 2 * p[i-1]) % MOD
            p[i] = (p[i-1] + dp[i-2]) % MOD
            

        return dp[n] % MOD

    def numTilings(self, n: int) -> int:
        MOD = 10**9 + 7
        if n <= 2: return n
        dp = [0]*(n+1)
        dp[0], dp[1], dp[2] = 1, 1, 2
        for i in range(3, n+1):
            dp[i] = (2*dp[i-1] + dp[i-3]) % MOD
        return dp[n]

# skip index 1d dp + operation can happen on the next idx from the used dp idx (e.g buying at d-7+1 = d-6 day, but using dp[d-7] value)

class Solution:
    def mincostTickets(self, days: List[int], costs: List[int]) -> int:
        travel_days = set(days)
        dp = [0] * (days[-1]+1) # minimum dollars you have to spend for all days upto this day, day 0 is a dummy value

        for d in range(days[-1]+1):
            if d in travel_days:
                dp[d] = min(dp[d-1] + costs[0], dp[max(d-7,0)]+costs[1], dp[max(d-30,0)]+costs[2]) 
                #the current minimum dollars, is either the previous day's dp plus one day cost, or the 7-day earlier dp plus 7-day cost assuming he buy a 7-day ticket at d-6 day or ...
            else:
                dp[d] = dp[d-1]
        #print(dp)
        return dp[-1]

# iterative 1d dp
class Solution:
    def maxA(self, n: int) -> int:
        if n<7:
            return n
        dp = [i+1 for i in range(n)]
        for i in range(6, n):
            for j in range(i-2): #if you want to use the result from previous dp, it must be at least i-3 or earlier result, if it is i-4, we could multiply dp[i-4] by 4-1=3
                dp[i] = max(dp[j] * (i-j-1), dp[i])
        return dp[-1]

# iterative 1d dp
class Solution:
    def numberOfWays(self, numPeople: int) -> int:
        m = 1000000007
        dp = [0] * (numPeople // 2 + 1)
        dp[0] = 1 # 0 pair of people
        for i in range(1, numPeople // 2 + 1):
            #pick a random pair, and split the circle into two: left (2j) and right (2i-2-2j = 2(i-1-j)), the number of ways for this pair is dp[j] * dp[i-j-1]
            # there could be 2j (0<=j<numPeople // 2) people on the left
            for j in range(i):
                dp[i] += dp[j] * dp[i - j - 1]
                dp[i] %= m
        return dp[numPeople // 2]


# O(n^2 ~ O n^3) -> Pseudo 3D DP / 2D DP with set + futuristic DP with set storing preivous actions
class Solution:
    def canCross(self, stones: List[int]) -> bool:

        n = len(stones)
        dp = [set() for _ in range(n)]
        dp[0].add(0)  # can reach stone 0 with jump 0


        for j in range(1, n):
            for i in range(j):
                k = stones[j] - stones[i]
                # if from stone i we could reach with k-1, k, or k+1, we can now reach j with jump k
                if k-1 in dp[i] or k in dp[i] or k+1 in dp[i]:
                    dp[j].add(k)
            if j == n - 1 and dp[j]:
                return True

        return len(dp[-1]) > 0

    def canCross(self, stones: List[int]) -> bool:

        if stones[0] != 0 or len(stones) < 2 or stones[1] != 1:
            return len(stones) == 1
        
        stone_set = set(stones)
        reachable = {}  # pos -> set of possible last jumps (k)
        reachable[0] = {0}
        
        for pos in stones:
            if pos not in reachable:
                continue
            for k in reachable[pos]: # isntead of checking all previous states, it check only for all previous jumps, update the future states
                for delta in [-1, 0, 1]:
                    next_k = k + delta
                    if next_k <= 0:
                        continue
                    next_pos = pos + next_k
                    if next_pos in stone_set:
                        if next_pos not in reachable:
                            reachable[next_pos] = set()
                        reachable[next_pos].add(next_k)
                        if next_pos == stones[-1]:
                            return True
        return stones[-1] in reachable

    

# top down DP (recusion + memory) with lru_cache
class Solution:   
    def minKnightMoves(self, x: int, y: int) -> int:
        # eqauivalent to the following
        # cache = {}
        # def dfs(x, y):
        #     key = (x, y)
        #     if key in cache:
        #         return cache[key]          # Return cached result
            
        #     # Original function body
        #     if x + y == 0:
        #         result = 0
        #     elif x + y == 2:
        #         result = 2
        #     else:
        #         result = min(dfs(abs(x-1), abs(y-2)), dfs(abs(x-2), abs(y-1))) + 1
            
        #     cache[key] = result            # Store the result
        #     return result

        @lru_cache(maxsize=None)
        def dfs(x, y):
            if x + y == 0:
                # base case: (0, 0)
                return 0
            elif x + y == 2:
                # base case: (1, 1), (0, 2), (2, 0)
                return 2
            else:
                return min(dfs(abs(x - 1), abs(y - 2)), dfs(abs(x - 2), abs(y - 1))) + 1

        return dfs(abs(x), abs(y))

    # BFS solution with classic leveling
    def minKnightMoves(self, x: int, y: int) -> int:
        visited= set([(0,0)])
        queue = deque([(0,0)])
        steps=1
        if x==y==0:
            return 0
        while queue:
            l = len(queue)
            for i in range(l):
                xx,yy = queue.popleft()
                neigbors = [(xx-2, yy+1),(xx-1,yy+2), (xx+1,yy+2), (xx+2, yy+1), (xx-2, yy-1),(xx-1,yy-2), (xx+1,yy-2), (xx+2, yy-1)]
                for node in neigbors:
                    #print(node)
                    if node[0] ==x and node[1]==y:
                        return steps
                    if node not in visited:
                        queue.append(node)
                        visited.add(node)
            steps+=1

