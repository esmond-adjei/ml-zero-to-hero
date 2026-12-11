---
category: "Literature Notes"
title: "The Matrix Calculus You Need For Deep Learning"
authors: [Terence Parr, Jeremy Howard]
year: 2018
citekey: parrMatrixCalculusYou2018
tags:
---
## The Matrix Calculus You Need For Deep Learning

> [!NOTE]
> **Metadata**
> - **Authors:** Terence Parr, Jeremy Howard
> - **Year:** 2018
> - **URL:** http://arxiv.org/abs/1802.01528
> - **Zotero:** [Full Text PDF](zotero://select/library/items/4P6S4L89)

### Formatted Bibliography

> [1]

T. Parr and J. Howard, “The Matrix Calculus You Need For Deep Learning,” Jul. 02, 2018, _arXiv_: arXiv:1802.01528. doi: [10.48550/arXiv.1802.01528](https://doi.org/10.48550/arXiv.1802.01528).

### Abstract

> [!NOTE]
> **Abstract**
> This paper is an attempt to explain all the matrix calculus you need in order to understand the training of deep neural networks. We assume no math knowledge beyond what you learned in calculus 1, and provide links to help you refresh the necessary math where needed. Note that you do not need to understand this material before you start learning to train and use deep learning in practice; rather, this material is for those who are already familiar with the basics of neural networks, and wish to deepen their understanding of the underlying math. Don't worry if you get stuck at some point along the way---just go back and reread the previous section, and try writing down and working through some examples. And if you're still stuck, we're happy to answer your questions in the Theory category at forums.fast.ai. Note: There is a reference section at the end of the paper summarizing all the key matrix calculus rules and terminology discussed here. See related articles at http://explained.ai

---

### Annotations

1. <mark class="hltr-red">.</mark> This paper is an attempt to explain all the matrix calculus you need in order to understand the training of deep neural networks. — [Page ](zotero://open-pdf/library/items/4P6S4L89?page=&annotation=VIRKCC4S)
2. <mark class="hltr-yellow">.</mark> Function z(x) is called the unit’s affine function — [Page 3](zotero://open-pdf/library/items/4P6S4L89?page=3&annotation=ZPFJNJNF)
3. <mark class="hltr-yellow">.</mark> The activation of the unit or units in the final layer is called the network output. — [Page 3](zotero://open-pdf/library/items/4P6S4L89?page=3&annotation=7F3DCLI7)
4. <mark class="hltr-yellow">.</mark> we minimize a loss function that compares the network’s final activation(x) with the target(x) (desired output of x) for all input x vectors. — [Page 3](zotero://open-pdf/library/items/4P6S4L89?page=3&annotation=RIZRH3T9)
5. <mark class="hltr-red">.</mark> matrix calculus — [Page 4](zotero://open-pdf/library/items/4P6S4L89?page=4&annotation=2URNJA5X)
6. <mark class="hltr-yellow">.</mark> unlike many more academic approaches, we strongly suggest first learning to train and use neural networks in practice and then study the underlying math. — [Page 4](zotero://open-pdf/library/items/4P6S4L89?page=4&annotation=Y2Y475A6)
7. <mark class="hltr-yellow">.</mark> f (x), you’ll often see f ′ and f ′(x) used as shorthands for  d  dx f (x) — [Page 5](zotero://open-pdf/library/items/4P6S4L89?page=5&annotation=4AF68BJ9)
8. <mark class="hltr-red">.</mark> partials — [Page 5](zotero://open-pdf/library/items/4P6S4L89?page=5&annotation=AWUFY9AQ)
9. <mark class="hltr-yellow">.</mark> We call this vector the gradient of f (x, y) — [Page 6](zotero://open-pdf/library/items/4P6S4L89?page=6&annotation=HICN22B2)
10. <mark class="hltr-yellow">.</mark> When we move from derivatives of one function to derivatives of many functions, we move from the world of vector calculus to matrix calculus — [Page 6](zotero://open-pdf/library/items/4P6S4L89?page=6&annotation=VVDHLGSB)
11. <mark class="hltr-yellow">.</mark> When we do so, we get the Jacobian matrix (or just the Jacobian) — [Page 6](zotero://open-pdf/library/items/4P6S4L89?page=6&annotation=BWJK6T6B)
12. <mark class="hltr-yellow">.</mark> We are using the so-called numerator layout but many papers and software will use the denominator layout — [Page 6](zotero://open-pdf/library/items/4P6S4L89?page=6&annotation=QF9SHDED)
13. <mark class="hltr-yellow">.</mark> The width of the Jacobian is n if we’re taking the partial derivative with respect to x because there are n parameters we can wiggle, each potentially changing the function’s value. Therefore, the Jacobian is always m rows for m equations — [Page 8](zotero://open-pdf/library/items/4P6S4L89?page=8&annotation=L94M28ID)
14. <mark class="hltr-yellow">.</mark> Element-wise binary operations on vectors, such as vector addition w + x, are important because we can express many common vector operations, such as the multiplication of a vector by a scalar, as element-wise binary operations. — [Page 9](zotero://open-pdf/library/items/4P6S4L89?page=9&annotation=NR2UNKKZ)
15. <mark class="hltr-yellow">.</mark> By “element-wise binary operations” we simply mean applying an operator to the first item of each vector to get the first item of the output, then to the second items of the inputs for the second item of the output, and so forth — [Page 9](zotero://open-pdf/library/items/4P6S4L89?page=9&annotation=HQF3MVMK)
16. <mark class="hltr-red">.</mark> The © symbol represents any element-wise operator (such as +) and not the ◦ function composition operator — [Page 9](zotero://open-pdf/library/items/4P6S4L89?page=9&annotation=MWKAMNPY)
17. <mark class="hltr-yellow">.</mark> That’s quite a furball, but fortunately the Jacobian is very often a diagonal matrix, — [Page 10](zotero://open-pdf/library/items/4P6S4L89?page=10&annotation=QWFFWVR6)
18. <mark class="hltr-yellow">.</mark> In a diagonal Jacobian, all elements off the diagonal are zero, ∂  ∂wj (fi(w) © gi(x)) = 0 where j 6= i.  (Notice that we are taking the partial derivative with respect to wj not wi.) Under what conditions are those off-diagonal elements zero? Precisely when fi and gi are contants with respect to wj,  ∂ ∂wj fi(w) = ∂  ∂wj gi(x) = 0. Regardless of the operator, if those partial derivatives go to zero, the  operation goes to zero, 0 © 0 = 0 no matter what, and the partial derivative of a constant is zero. — [Page 10](zotero://open-pdf/library/items/4P6S4L89?page=10&annotation=UUD5G9YM)
19. <mark class="hltr-blue">.</mark> the general function f (w) in the binary elementwise operation is often just the vector w. — [Page 10](zotero://open-pdf/library/items/4P6S4L89?page=10&annotation=N4CRJZWM)

> **Note:** so f(w) = w behaves like identity function as a result of the simple vector arithmetic.

then why introduce f(.) to confuse people :laugh:

1. <mark class="hltr-yellow">.</mark> ⊗ is sometimes called the Hadamard product — [Page 11](zotero://open-pdf/library/items/4P6S4L89?page=11&annotation=MAG4FG56)
2. <mark class="hltr-yellow">.</mark> The partial derivatives of vector-scalar addition and multiplication with respect to vector x use our element-wise rule — [Page 12](zotero://open-pdf/library/items/4P6S4L89?page=12&annotation=SK9CGP3S)

![parrMatrixCalculusYou2018-12-x90-y611](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-12-x90-y611.png)

![parrMatrixCalculusYou2018-12-x63-y457](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-12-x63-y457.png)

![parrMatrixCalculusYou2018-12-x63-y356](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-12-x63-y356.png)

![parrMatrixCalculusYou2018-12-x63-y255](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-12-x63-y255.png)

![parrMatrixCalculusYou2018-12-x63-y169](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-12-x63-y169.png)

![parrMatrixCalculusYou2018-13-x67-y703](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-13-x67-y703.png)

![parrMatrixCalculusYou2018-13-x74-y409](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-13-x74-y409.png)

![parrMatrixCalculusYou2018-13-x465-y314](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-13-x465-y314.png)

![parrMatrixCalculusYou2018-13-x118-y208](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-13-x118-y208.png)

![parrMatrixCalculusYou2018-13-x111-y74](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-13-x111-y74.png)

3. <mark class="hltr-yellow">.</mark> The chain rule is conceptually a divide and conquer strategy (like Quicksort) that breaks complicated expressions into subexpressions whose derivatives are easier to compute. — [Page 14](zotero://open-pdf/library/items/4P6S4L89?page=14&annotation=XUBGF4TA)
4. <mark class="hltr-yellow">.</mark> forward differentiation and backward differentiation — [Page 16](zotero://open-pdf/library/items/4P6S4L89?page=16&annotation=FZN3S64T)

![parrMatrixCalculusYou2018-16-x71-y170](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-16-x71-y170.png)

![parrMatrixCalculusYou2018-16-x281-y170](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-16-x281-y170.png)

5. <mark class="hltr-yellow">.</mark> his process is also how automatic differentiation works in libraries like PyTorch. So, by solving derivatives manually in this way, you’re also learning how to define functions for custom neural networks in PyTorch. — [Page 16](zotero://open-pdf/library/items/4P6S4L89?page=16&annotation=GCVB3FBI)
6. <mark class="hltr-yellow">.</mark> Enter the “law” of total derivatives, which basically says that to compute dy  dx , we need to sum up all possible contributions from changes in x to the change in y. — [Page 19](zotero://open-pdf/library/items/4P6S4L89?page=19&annotation=5DXYARL7)

![parrMatrixCalculusYou2018-19-x81-y569](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-19-x81-y569.png)

7. <mark class="hltr-yellow">.</mark> single-variable total-derivative chain rule — [Page 19](zotero://open-pdf/library/items/4P6S4L89?page=19&annotation=MSDSCBZ4)

![parrMatrixCalculusYou2018-19-x88-y454](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-19-x88-y454.png)

8. <mark class="hltr-red">.</mark> The total derivative assumes all variables are potentially codependent whereas the partial derivative assumes all variables but x are constants. — [Page 19](zotero://open-pdf/library/items/4P6S4L89?page=19&annotation=Q3K9PBGQ)
9. <mark class="hltr-yellow">.</mark> All of the derivatives are shown as partial derivatives because f and ui are functions of multiple variables. — [Page 19](zotero://open-pdf/library/items/4P6S4L89?page=19&annotation=LLPNHQ6X)
10. <mark class="hltr-yellow">.</mark> The left side of the equation looks like a typical partial derivative but the right-hand side is actually the total derivative — [Page 19](zotero://open-pdf/library/items/4P6S4L89?page=19&annotation=FLHXHPJG)

> **Note:** dx/dx should probably be du_2/dx
> **Note:** should probably keep the addition term as 2 products
>
> ![parrMatrixCalculusYou2018-20-x90-y165](parrMatrixCalculusYou2018/parrMatrixCalculusYou2018-20-x90-y165.png)

1. <mark class="hltr-yellow">.</mark> Unfortunately, the chain rule given in this section, based upon the total derivative, is universally called “multivariable chain rule” — [Page 20](zotero://open-pdf/library/items/4P6S4L89?page=20&annotation=BTPTG4Z4)
