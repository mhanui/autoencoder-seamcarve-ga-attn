import matplotlib.pyplot as plt

def show_triplet(img, energy, seam_img, titles=("Input","Energy","Seam")):
    fig,axs = plt.subplots(1,3,figsize=(12,4))
    axs[0].imshow(img); axs[0].set_title(titles[0]); axs[0].axis("off")
    axs[1].imshow(energy, cmap="viridis"); axs[1].set_title(titles[1]); axs[1].axis("off")
    axs[2].imshow(seam_img); axs[2].set_title(titles[2]); axs[2].axis("off")
    plt.tight_layout(); plt.show()
