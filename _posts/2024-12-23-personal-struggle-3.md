---
title: "个人的奋斗（三）"
date: 2024-12-23 20:00:00 +0800
permalink: /posts/2024-12-23-personal-struggle-3/
tags: [AI与科研, 教育与成长, 日常碎碎念]
series: "个人的奋斗"
series_order: 3
excerpt: "北京冬至前后的随想：从《矩阵计算六讲》、代码验证与 Lean 形式化证明，聊到用算法表达思想。"
toc: true
mathjax: false
---

## 1. 读《矩阵计算六讲》：算法与即时反馈

最近北京天气变冷了，我也就很少闲逛。

<figure id="fig-01" class="post-figure">
  <img src="/images/posts/personal-struggle-3/01.jpg" alt="都这样了怎么还不下雪？" loading="lazy" decoding="async" data-zoomable>
  <figcaption>都这样了怎么还不下雪？</figcaption>
</figure>

周五晚上的垃圾时间，我翻完了从毕业的师兄那继承的《矩阵计算六讲》。

打开这样的数学书，里面基本长这样：

> **定理3.2（广义Shur分解定理）设条件A B C， 则有D E F。**
> 证明：
> 先考虑只有A的情形
> 若加入B，则可以验证 D
> 此外，由于C
> 容易看出 E F，得证                           □

而全书分布着若干这种定理-证明块，几乎没有插图，以字母数字和符号为主，语言严谨克制。

<figure id="fig-02" class="post-figure">
  <img src="/images/posts/personal-struggle-3/02.jpg" alt="个人的奋斗（三）" loading="lazy" decoding="async" data-zoomable>
</figure>

但这本书我看的津津有味，因为他有几个特点：

1. **目标明确**：我们就是要算矩阵的本征值/本征矢
1. **步骤清晰**：除了定理，还给出了多个算法步骤，输入输出，限制条件一目了然
1. **逐级构建**：一开始讲最简单的方法，然后再用这些方法构建更复杂和强大的方法

于是，我整理之后，发现可以把它整理成若干个简单算法，复合后形成最终算法：

<figure id="fig-03" class="post-figure">
  <img src="/images/posts/personal-struggle-3/03.jpg" alt="部分算法举例" loading="lazy" decoding="async" data-zoomable>
  <figcaption>部分算法举例</figcaption>
</figure>

这里，每一个单词都是一个算法，它的下级代表组成它的子算法，可以看到，多数算法到最后，都要用名为House的算法，但这个算法其实巨简单，真是非常amazing啊。

<figure id="fig-04" class="post-figure">
  <img src="/images/posts/personal-struggle-3/04.jpg" alt="复杂度差不多是这种程度" loading="lazy" decoding="async" data-zoomable>
  <figcaption>复杂度差不多是这种程度</figcaption>
</figure>

更有意思的是，你可以直接去实现这个算法，然后以调包的方式来逐步构造，这一个过程没有索然无味的阅读证明，而是反馈很快的代码编写。对不对好不好，跑一跑就明了。

<figure id="fig-05" class="post-figure">
  <img src="/images/posts/personal-struggle-3/05.jpg" alt="事实上，这本书讲的方法都在MATLAB的某个预装程序里实现了" loading="lazy" decoding="async" data-zoomable>
  <figcaption>事实上，这本书讲的方法都在MATLAB的某个预装程序里实现了</figcaption>
</figure>

我有个朋友，之前是做纯理论的，也就是一支笔一张纸开始做研究，近期开始转向做计算，也就是写代码跑程序，尽管两者其实并不互斥，但他说：学起来感觉更有收获感了，推了半天，别人的理论还是别人的，但是动手写一些代码，跑一些结果，就感觉有了自己的收获。

<figure id="fig-06" class="post-figure">
  <img src="/images/posts/personal-struggle-3/06.jpg" alt="个人的奋斗（三）" loading="lazy" decoding="async" data-zoomable>
</figure>

我和他交流下来有个共识：都说数学是最精确的语言，但其实代码比数学更精确，推导的正确性需要别人来验证，但代码的正确性跑一跑就知道。

<figure id="fig-07" class="post-figure">
  <img src="/images/posts/personal-struggle-3/07.jpg" alt="不会出现这种模棱两可的情况" loading="lazy" decoding="async" data-zoomable>
  <figcaption>不会出现这种模棱两可的情况</figcaption>
</figure>

所以，数学书的定理，或许可以变成一个个函数：

Shur(M) --> E

给定输入，就能给输出，要验证，可以把正确的输入输出用来测试，测试覆盖都范围越大，就越能确保正确性。

<figure id="fig-08" class="post-figure">
  <img src="/images/posts/personal-struggle-3/08.jpg" alt="测试覆盖不足的例子：无线耳机" loading="lazy" decoding="async" data-zoomable>
  <figcaption>测试覆盖不足的例子：无线耳机</figcaption>
</figure>

但是，有人就要说了，假如我的定理是：自然数有无限多个。 你怎么变成函数，f(x)＝x+1么，这算哪门子证明，更不用说许多要用三段论证明的，没有明确输入输出的呢？

诶确实，三段论这属于逻辑学了，也是许多证明的基础。

但是熟悉的朋友都知道，逻辑命题也是可以被形式化验证的，命题 p且q 是否正确，只需要知道p和q正确性就行。

基于这种思想，MIT搞了个叫Lean的程序，实现了这个功能。

<figure id="fig-09" class="post-figure">
  <img src="/images/posts/personal-struggle-3/09.jpg" alt="一个例子" loading="lazy" decoding="async" data-zoomable>
  <figcaption>一个例子</figcaption>
</figure>

它要求使用者将一个定理“形式化”为计算机可以处理的逻辑形式，然后下面写证明过程，计算机会对这个过程进行运算，检查是否能得到目标结论。

换句话说，**某天有人证明了黎曼猜想**，不需要全世界少数能看懂的大佬出来背书，只需要他把证明过程这么形式化一下，**每个有电脑的人都可以来验证**。

<figure id="fig-10" class="post-figure">
  <img src="/images/posts/personal-struggle-3/10.jpg" alt="个人的奋斗（三）" loading="lazy" decoding="async" data-zoomable>
</figure>

而且，程序的好处就是可以**重复调用**和**逐步构建。**许多大佬在证明数学题的时候，会拿起粉笔：

啊，我们先证明几个引理。

然后，把这个几个引理组合一下，定理就水灵灵的被证明了。

<figure id="fig-11" class="post-figure">
  <img src="/images/posts/personal-struggle-3/11.jpg" alt="个人的奋斗（三）" loading="lazy" decoding="async" data-zoomable>
</figure>

## 2. 从代码测试到 Lean 形式化验证

因此，陶哲轩就认为，**以后做数学和做软件开发没有区别**：大家为了证明某个大定理，只用分解为多个小定理，然后分派给不同的人来做。无限细分下去，本科生，乃至初高中生都可以参与世界级难题的证明，反正电脑报bug就说明证明写的不对，电脑全部pass了就说明定理证明正确。

<figure id="fig-12" class="post-figure">
  <img src="/images/posts/personal-struggle-3/12.jpg" alt="个人的奋斗（三）" loading="lazy" decoding="async" data-zoomable>
</figure>

时代变了，大人😇，数学的工业化时代来临！！！

不过，除了做AI4Math的那批人，大家都还不关注Lean，因为实在是太难写了，有人评价为“一个简单证明磕磕绊绊写半天，像在玩推箱子”

<figure id="fig-13" class="post-figure">
  <img src="/images/posts/personal-struggle-3/13.jpg" alt="个人的奋斗（三）" loading="lazy" decoding="async" data-zoomable>
</figure>

## 3. 用算法表达思想与新一年计划

扯远了，我们可以看到的思想是，一切都可以算法化，程序化和软件化，并且构造的过程可以帮助你更精确的理解，更好的与人合作。这思路对于其他自然科学当然也适用

比如，高中生学习速度，位移，加速度，就略显枯燥，但是让他们写个小程序来模拟，也不用刷题，很快就能把这些概念搞个七七八八。

<figure id="fig-14" class="post-figure">
  <img src="/images/posts/personal-struggle-3/14.jpg" alt="个人的奋斗（三）" loading="lazy" decoding="async" data-zoomable>
</figure>

而大学生，学了半天电动力学，还能记得怎么手解麦克斯韦方程组就算不错了。遇到真实世界的问题手推不了一点，但如果能用基本原理写个程序，那可以做很多有趣的事，对原理的理解也会远超常人。

<figure id="fig-15" class="post-figure">
  <img src="/images/posts/personal-struggle-3/15.jpg" alt="学完光学造个彩虹很正常吧" loading="lazy" decoding="async" data-zoomable>
  <figcaption>学完光学造个彩虹很正常吧</figcaption>
</figure>

不过这个仍然很小众，属于咱们书呆子的个人娱乐，今天我想聊的问题是：

政治历史哲学的思想，可以这样做吗？

答案是，或许可以。

桥水基金的创始人达利欧在17年出版了一本叫“原则”的成功学，厚皮硬质封面，看起来很牛，高中的时候瞄过一眼，就放弃了。

<figure id="fig-16" class="post-figure">
  <img src="/images/posts/personal-struggle-3/16.jpg" alt="长这样" loading="lazy" decoding="async" data-zoomable>
  <figcaption>长这样</figcaption>
</figure>

> 但是最近看到他上传了一个“经济机器是如何运行的”视频之后深表赞赏（视频动效和思想都很简洁漂亮），他在18年的采访中说，“**你不学会如何用算法表达自己的思想，可能就会失业**”

<figure id="fig-17" class="post-figure">
  <img src="/images/posts/personal-struggle-3/17.jpg" alt="里面还预见性的提到机器学习算法对市场的颠覆性作用" loading="lazy" decoding="async" data-zoomable>
  <figcaption>里面还预见性的提到机器学习算法对市场的颠覆性作用</figcaption>
</figure>

于是我就有了一个有趣的想法：

**如果我每看一本书，就把里面的观点，思想抽象为一个函数，然后用这些函数构建更复杂的思想，或者用他们来模拟**，是否会更有趣，更能利用这些书本的智慧呢？

这是难的。物竞天择，适者生存，这样一个简单的观点背后，需要一整个遗传算法的设计，其中参数如何设置都未可知，对结果影响也很大。

<figure id="fig-18" class="post-figure">
  <img src="/images/posts/personal-struggle-3/18.jpg" alt="遗传算法 一种模拟自然选择过程的算法" loading="lazy" decoding="async" data-zoomable>
  <figcaption>遗传算法 一种模拟自然选择过程的算法</figcaption>
</figure>

而人人生而平等的观念，也并不是自然的，因为每个人的固有特质都是服从正态分布的，但财富是幂律分布，这些东西带有很多未可知的统计因素。

<figure id="fig-19" class="post-figure">
  <img src="/images/posts/personal-struggle-3/19.jpg" alt="一组看似矛盾的基本假设和实际现象" loading="lazy" decoding="async" data-zoomable>
  <figcaption>一组看似矛盾的基本假设和实际现象</figcaption>
</figure>

但有一点，将这些观点算法化，程序化的过程，其实就包含了洞察和思考，并且如果算法本身调整后能与实际趋势吻合，就具有很强的价值。

<figure id="fig-20" class="post-figure">
  <img src="/images/posts/personal-struggle-3/20.jpg" alt="基于人人“生而平等”的假设设计的算法，表现出了财富的幂律分布，很有启发性" loading="lazy" decoding="async" data-zoomable>
  <figcaption>基于人人“生而平等”的假设设计的算法，表现出了财富的幂律分布，很有启发性</figcaption>
</figure>

说到这里，我才意识到，这其实是我潜意识一直想做的事情：数学建模。只是这次把它用于读书上，尤其是人文领域的书。

几年前惊悉清华开设计算法学专业，而大模型出现之后，这一风头更盛，法律AI小助手大量出现，几年前我一朋友就说，律所招实习生变少了，因为有软件可以自动完成报告。

<figure id="fig-21" class="post-figure">
  <img src="/images/posts/personal-struggle-3/21.jpg" alt="个人的奋斗（三）" loading="lazy" decoding="async" data-zoomable>
</figure>

但把条文本身代码化数字化的过程，还算是很新的，如果我们能一定程度把法律程序化，在计算机里调整它，运行它，会不会发现有趣的新现象呢？

这应该是难的，有启发的，有趣的，能促进学习的，至少，也能做成一个游戏，供大家在赏玩中学习，教育意义也很大。

好了，观点有些散乱，这里附加几个游戏，我认为很好体现了上面的观点：（娱乐和教育属性都很强）

1. 信任的进化（evolution of trust）
1. 急救模拟（Full Code）
1. 参数生命（parametric life)

《游戏改变世界》一书中提到，最好的教育模式就是游戏化的教育，我觉得这想法有搞头。

刚过冬至，2024年也要结束了，新的一年希望能在好玩的游戏里学到新东西，然后有机会的话，多读书，然后把他们做成好玩的游戏！
