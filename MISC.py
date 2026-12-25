from typing import Any


class Solution:
    def findDifference(self, nums1: List[int], nums2: List[int]) -> List[List[int]]:
        set1, set2 = set(nums1), set(nums2)
        #intersection = set1 & set2
        return [list[Any](set1 - set2), list(set2 - set1)]

# easiest hashmap for position mapping: O(1) lookup time + O(N) space + O(N) time (instead of O(N^2))
class Solution:
    def anagramMappings(self, nums1: list[int], nums2: list[int]) -> list[int]:
        hashmap = {nums2[i]: i for i in range(len(nums2))} # the position of num in nums2
        return [hashmap[n] for n in nums1] # the nums1->nums2 position mapping using the hashmap


# sorting frequency hashmap 
class Solution:
    def closeStrings(self, word1: str, word2: str) -> bool:
        # Step 1: check if both have same unique letters
        if set(word1) != set(word2):
            return False
        
        # Step 2: check if sorted counts match
        # swapping two values does not change frequency, but it guarantees to put the to-be-swapped groups to the correct positions
        return sorted(Counter(word1).values()) == sorted(Counter(word2).values())

class TrieNode:
    def __init__(self):
        self.children = {}  # Mapping from character to TrieNode
        self.is_end = False  # Marks if this node represents the end of a word

class Trie:
    def __init__(self):
        self.root = TrieNode()
    
    def insert(self, word: str) -> None:
        node=self.root # use a current pointer for the node
        for c in word:
            if c not in node.children:
                node.children[c] = TrieNode()
            node = node.children[c]
        node.is_end = True

    def search(self, word: str) -> bool:
        node=self.root # use a current pointer for the node
        for c in word:
            if c not in node.children:
                return False               
            node = node.children[c]       
        return node.is_end #return True if node.is_end else False
        
    def startsWith(self, prefix: str) -> bool:
        node=self.root # use a current pointer for the node
        for c in prefix:
            if c not in node.children:
                return False               
            node = node.children[c]       
        return True #return True if find a prefix
        


# Your Trie object will be instantiated and called as such:
# obj = Trie()
# obj.insert(word)
# param_2 = obj.search(word)
# param_3 = obj.startsWith(prefix)

#DFS on Trie
class TrieNode:
    def __init__(self):
        self.children = {}
        self.isWord = False

class WordDictionary:
    def __init__(self):
        self.root = TrieNode()
    
    def addWord(self, word: str) -> None:
        node = self.root
        for char in word:
            if char not in node.children:#avoid overwritten
                node.children[char] = TrieNode()
            node = node.children[char]
        node.isWord = True
#----------------- standard trie design above -----------------
    def search(self, word: str) -> bool:
        node = self.root

        def recursionSearch(j, node): #pass the current char and node to continue the search
            for i in range(j, len(word)):#start the search on word[j]
                if word[i] == ".":
                    for n in node.children.values():
                        if recursionSearch(i+1, n):
                            return True
                    return False # if search fails on all children return false                          
                else:
                    if word[i] in node.children:
                        node = node.children[word[i]]
                    else:
                        return False
            return node.isWord

        return recursionSearch(0, node)


# Your WordDictionary object will be instantiated and called as such:
# obj = WordDictionary()
# obj.addWord(word)
# param_2 = obj.search(word)



# prefix & suffix
class Solution:
    def productExceptSelf(self, nums: List[int]) -> List[int]:
        res=[1] * len(nums) #res array is O(n) but only O(1) extra space

        for i in range(1, len(nums)):#need to store all prefix product for backward pass, they can't be computed on the fly in backward pass, since nums[i] need to be reused, you can't modify nums at this time
            res[i] = res[i-1] * nums[i-1] #res is the prefix product array

        curSuffixProduct=1 # O(1) extra space: you no longer need to store the suffix array in nums since each entry will be used only once and can be computed on the fly
        for j in range(len(nums)-1, -1, -1):
            res[j] *= curSuffixProduct
            curSuffixProduct *= nums[j] #update curSuffixProduct for next res
        return res
    


        

class Solution: # Boyer-Moore Voting Algorithm
    def majorityElement(self, nums: List[int]) -> int:
        cadidate=None
        count=0 #the support of current candidate vs opposition
        for i in nums:
            if count==0:  #if two candidate count is the same count==0: whoever won the next vote is the new candidate
                candidate = i
            if i!=candidate:
                count-=1
            else:
                count+=1
        return candidate

# _dontcare,_,_,_,_,_,candidate,c,c,c,c,c,c,c,c


#rotation is equivalent to 3 reversion
class Solution:
    def rotate(self, nums: List[int], k: int) -> None:
        """
        Do not return anything, modify nums in-place instead.
        """
        n=len(nums)

        k %= n  # Rotating an array by k steps is equivalent to rotating it by k % n steps.
        nums[:n-k] = reversed(nums[:n-k])
        nums[n-k:] = reversed(nums[n-k:])
        nums[:]= reversed(nums) #in place modification, no return or rebind is allowed
    
    # 4,3,2,1,7,6,5
    # 5,6,7,1,2,3,4

        
class Solution: # reverse a 32 bit unsigned int
    # @param n, an integer
    # @return an integer
    def reverseBits(self, n): # left and right shift and & | operator
        # for _ in range(32):
        #     result = (result << 1) | (n & 1)
        #     n >>= 1
        # return result

        return int(bin(n)[2:].zfill(32)[::-1], 2)
        

# Divide and Conquer + BST
# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right
class Solution:
    def sortedArrayToBST(self, nums: List[int]) -> Optional[TreeNode]:
        if not nums:
            return None
        mid = len(nums)//2
        node = TreeNode(nums[mid]) #creat the root node
        node.left = self.sortedArrayToBST(nums[:mid]) # divide nums into half
        node.right = self.sortedArrayToBST(nums[mid+1:]) # and conquer by setting its left and right node
        return node #return the current root


# Bit operation
class Solution:
    def hammingWeight(self, n: int) -> int:
        #return sum([int(c) for c in str(bin(n))[2:]])

        sum = 0
        while (n != 0): #eventually n will be 0 after shifting
            sum+=n &1 # take the last bit
            n >>= 1 # unsigned shift left one bit -> remove the last bit
        
        return sum
        
class Solution:
    def singleNumber(self, nums: List[int]) -> int:
        res = 0
        for shift in range(32):
            b = sum([(nums[i]>> shift)&1 for i in range(len(nums))])%3
            res += (b << shift)
        if res >= 2 ** 31: # convert to negative if num out of range
            res -= 2 ** 32
        return res
    
# Brian Kernighan's Algorithm
class Solution:
    def rangeBitwiseAnd(self, left: int, right: int) -> int:
        # res = left
        # for i in range(left+1, right+1):
        #     res = i & res
        #     if res ==0:
        #         return 0
        # return res
        
        while left < right: # keep turning off the rightmost "1" bit until right is smaller than left, at this point, right will be the common prefix for ALL numbers in the range!
            right &= (right - 1) # whenever you do this, you change the rightmost "1" bit to "0" bit in right
        return right # this is the common prefix for ALL numbers in the range, it is also the answer -> AND all numbers!

# DP: current ans = the DP answer from current number without the last 1 bit + 1
class Solution:
    def countBits(self, n: int) -> List[int]:
        ans = [0] * (n + 1)
        for x in range(1, n + 1):
            ans[x] = ans[x & (x - 1)] + 1 # 
        return ans 

#trie prefix tree + dfs + backtracking
class TrieNode:
    def __init__(self):
        self.children = {}
        self.word = None
        #don't know its own char

class Solution:
    def findWords(self, board: List[List[str]], words: List[str]) -> List[str]:
        root = TrieNode()
        curr = root

        #buid the trie prefix tree
        for word in words:
            for c in word:
                if c not in curr.children:
                    curr.children[c] = TrieNode() #store the current char as a TrieNode
                    curr = curr.children[c]
                else:
                    curr = curr.children[c]
            curr.word = word #store the whole word
            #print("stored",word)
            curr = root

        #dfs on the board
        def dfs(i, j, node):
            c = board[i][j]
            if c in node.children:
                #print(c, "current char in keys")
                if node.children[c].word!= None:
                    res.append(node.children[c].word)
                    node.children[c].word = None #avoid duplicate

                node = node.children[c]

                board[i][j] = "-" #The same letter cell may not be used more than once in a word.                
                for x,y in [(0,1),(0,-1),(1,0),(-1,0)]:
                    if 0<=i+x<len(board) and 0<=j+y<len(board[0]):
                        dfs(i+x, j+y, node)

                board[i][j] = c #backtrack

            else:
                return

        res = []
        for i in range(len(board)):
            for j in range(len(board[0])):
                dfs(i, j, root)

        return res

        
#hash map in hash map / create n hashmap for n iterations
class Solution:
    def maxPoints(self, points: List[List[int]]) -> int:
        from collections import defaultdict
        
        res = 1
        for i in range(len(points)):
            count = defaultdict(int)
            for j in range(i+1, len(points)):
                if points[j][0] - points[i][0] == 0:
                    slope = float("inf")
                else:
                    slope = (points[j][1] - points[i][1]) /(points[j][0] - points[i][0]) 
                count[slope] += 1

                res = max(res, count[slope]+1)

        return res

        
class Solution:
    # O(n) + O(1) cyclic sort: use input array with idx as hash map
    def firstMissingPositive(self, nums: List[int]) -> int:
        n = len(nums)

        # Use cycle sort to place positive elements smaller than n
        # at the correct index
        i = 0
        while i < n:
            correct_idx = nums[i] - 1
            if 0 < nums[i] <= n and nums[i] != nums[correct_idx]:
                # swap
                nums[i], nums[correct_idx] = nums[correct_idx], nums[i]
            else:
                i += 1

        # Iterate through nums
        # return smallest missing positive integer
        for i in range(n):
            if nums[i] != i + 1:
                return i + 1

        # If all elements are at the correct index
        # the smallest missing positive number is n + 1
        return n + 1

# use input array with idx as hash map
    def firstMissingPositive(self, nums: List[int]) -> int:
        for i in range(len(nums)):
            if nums[i]<0:
                nums[i]=0

        for i in range(len(nums)):

            val = abs(nums[i])

            if 0<val<=len(nums):
                if nums[val-1]>0:
                    nums[val-1] *= -1
                elif nums[val-1]==0:
                    nums[val-1] = -val

            #print(nums)

        for i in range(len(nums)):
            if nums[i] >= 0:
                return i+1
        return len(nums)+1




# hash map for prefix sum
class Solution:
    def subarraySum(self, nums: List[int], k: int) -> int:
        res= 0
        curSum =0 
        prefixSum = collections.defaultdict(int)
        prefixSum[0]=1 #Every array must has a prefix sum subarray = 0, so when curSum = k the whole array will be counted

        for i in nums:
            curSum+=i
            res += prefixSum[curSum-k] #prefix sum upto current number - some previous prefix sum = k

            prefixSum[curSum] +=1
        #print(prefixSum)
        return res



# hwo to use yield and yield from
class Solution:
    def leafSimilarDFS(self, root1: Optional[TreeNode], root2: Optional[TreeNode]) -> bool:
        res = []
        def dfs(root):
            if root==None:
                return 
            elif root.left==root.right==None:
                res.append(root.val)
            else:
                dfs(root.left)
                dfs(root.right)
        dfs(root1)
        res1=res
        res=[]
        dfs(root2)
        return res==res1
        
    def leafSimilar(self, root1, root2):
        def dfs(node):
            if node:
                if not node.left and not node.right:
                    yield node.val
                # for val in dfs(node.left):
                #     yield val
                # for val in dfs(node.right):
                #     yield val
                yield from dfs(node.left)
                yield from dfs(node.right)

        return list(dfs(root1)) == list(dfs(root2))


# hashing + ord(char)->number + string grouping
class Solution:
    def groupStrings(self, strings: List[str]) -> List[List[str]]:
        groups = defaultdict(list)
        for s in strings:
            key = tuple((ord(c) - ord(s[0])) % 26 for c in s)
            groups[key].append(s)
        return list(groups.values())


# Binary Index Tree: remove the rightmost 1 bit from children -> root
class NumArray:
    
    def __init__(self, nums):
        self.n = len(nums)
        self.nums = nums[:]             # original array for indexing
        self.bit = [0] * (self.n + 1)   # Fenwick Tree
        for i in range(self.n):
            self._update_bit(i, nums[i])

    def _update_bit(self, index, delta):
        index += 1  # 1-based indexing for BIT
        while index <= self.n:
            self.bit[index] += delta # storing the partial sum from parent -> children index (e.g. (4, 6])
            index += index & -index # magic updating

    def _query_bit(self, index): # log(n) finding the sum from idx 0 -> index
        index += 1
        total = 0
        while index > 0:
            total += self.bit[index]
            index -= index & -index
        return total

    def update(self, index, val):
        delta = val - self.nums[index]
        self.nums[index] = val
        self._update_bit(index, delta)

    def sumRange(self, left, right):
        return self._query_bit(right) - self._query_bit(left - 1) if left > 0 else self._query_bit(right)



# Minimax problem: 假设对手会尽力让你最难受，那你就选那个「即使对手全力针对你，结果也相对最好」的选择。也就是：最小化你可能遇到的最大损失（minimize the maximum loss）。

class Solution:
    def findSecretWord(self, words: List[str], master: 'Master') -> None:
        # while words:
        #     guess = random.choice(words)
        #     k = master.guess(guess)
        #     if k == 6:
        #         return
        #     # 只保留和 guess 恰好匹配 k 位的词
        #     words = [w for w in words if sum(a == b for a, b in zip(w, guess)) == k]

        def match(a, b):
            return sum(x == y for x, y in zip(a, b))

        candidates = words
        while candidates:
            # 按匹配数分组，挑"最大那组"最小的词
            guess = min(
                candidates,
                key=lambda g: max(Counter(match(g, w) for w in candidates if w != g).values(), default=0)
            )
            # 从里往外看：

            # match(g, w) for w in candidates if w != g：假设猜 g，算出它和其他每个候选词的匹配位数。
            # Counter(...)：统计每种匹配数有多少个词，例如 {0: 50, 1: 30, 2: 8}。
            # max(....values(), default=0)：取最大那组的大小，这里是 50，也就是最坏情况下还剩 50 个词。候选词只剩 g 一个时 Counter 是空的，default=0 用来避免报错。
            # min(candidates, key=...)：对每个 g 都算一遍这个最坏值，返回最坏值最小的那个词。
            k = master.guess(guess)
            if k == 6:
                return
            candidates = [w for w in candidates if match(guess, w) == k]
# acckzz
# acckza -> 5
# bcckzz -> 5
# bbckzz -> 4
# abcczz -> 4

        